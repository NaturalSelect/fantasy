package typesafe

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"charm.land/fantasy"
)

const (
	maxReferenceBytes      = 1024
	maxTotalReferenceBytes = 65536
	maxImageBytes          = 16 << 20
	maxRequestBodyBytes    = 32 << 20
)

func checkImage(file fantasy.FilePart, source string) (fantasy.FilePart, error) {
	switch file.MediaType {
	case "image/png", "image/jpeg":
	case "image/jpg":
		file.MediaType = "image/jpeg"
	default:
		return file, invalidArgumentf("%s: TypeSafe accepts only PNG and JPEG files, got %q", source, file.MediaType)
	}
	if len(file.Data) == 0 {
		return file, invalidArgumentf("%s: file has no data", source)
	}
	if len(file.Data) > maxImageBytes {
		return file, invalidArgumentf("%s exceeds TypeSafe's documented limit of 16 MiB per image", source)
	}
	if http.DetectContentType(file.Data) != file.MediaType {
		return file, invalidArgumentf("%s: image signature does not match %s", source, file.MediaType)
	}
	return file, nil
}

func overlaps(ref string, stringsToAvoid []string) bool {
	for _, s := range stringsToAvoid {
		if s != "" && (strings.Contains(s, ref) || strings.Contains(ref, s)) {
			return true
		}
	}
	return false
}

func usedReferences(texts, refs []string) map[string]bool {
	var byFirstByte [256][]string
	for _, ref := range refs {
		byFirstByte[ref[0]] = append(byFirstByte[ref[0]], ref)
	}
	used := make(map[string]bool, len(refs))
	for _, text := range texts {
		// NOTE: TypeSafe consumes matches left to right; two references cannot share a byte.
		for len(text) > 0 && len(used) < len(refs) {
			advance := 1
			for _, ref := range byFirstByte[text[0]] {
				if strings.HasPrefix(text, ref) {
					used[ref] = true
					advance = len(ref)
					break
				}
			}
			text = text[advance:]
		}
	}
	return used
}

func assetReference(sum [sha256.Size]byte, reserved []string) (string, error) {
	ref := fmt.Sprintf("image_%x", sum[:8])
	if !overlaps(ref, reserved) {
		return ref, nil
	}
	if ref := fmt.Sprintf("%X", sum[:12]); !overlaps(ref, reserved) {
		return ref, nil
	}
	// NOTE: A caller can reserve the entire ASCII alphabet; private-use characters are valid UTF-8 references.
	start := int(binary.BigEndian.Uint16(sum[:]))
	for offset := range 0xfffe {
		if ref := string(rune(0xf0000 + (start+offset)%0xfffe)); !overlaps(ref, reserved) {
			return ref, nil
		}
	}
	return "", invalidArgumentf("cannot generate a non-overlapping image reference; use Assets")
}

func (r *wireRequest) addImages(input []fantasy.MessagePart, segments []string, indices []int, named map[string]fantasy.FilePart) error {
	var reserved, values []string
	if len(indices) > 0 {
		questions, err := json.Marshal(r.Questions)
		if err != nil {
			return &fantasy.Error{Title: "invalid argument", Message: "encode questions: " + err.Error(), Cause: err}
		}
		if err := scanValue(questions, 0, func(s string, _ bool) { reserved = append(reserved, s) }); err != nil {
			return &fantasy.Error{Title: "invalid argument", Message: "read question references: " + err.Error(), Cause: err}
		}
	}
	collectValue := func(s string, isKey bool) {
		if !isKey {
			values = append(values, s)
		}
	}
	if len(named) > 0 {
		for _, q := range r.Questions {
			fields, err := json.Marshal([2]any{q.Instructions, q.Criteria})
			if err == nil {
				err = scanValue(fields, 0, collectValue)
			}
			if err != nil {
				return &fantasy.Error{Title: "invalid argument", Message: "read question references: " + err.Error(), Cause: err}
			}
		}
	}
	questionText := len(values)
	references := func(refs []string) (map[string]bool, error) {
		if len(refs) == 0 {
			return nil, nil
		}
		values = values[:questionText]
		if err := scanValue(r.State, 0, collectValue); err != nil {
			return nil, &fantasy.Error{Title: "invalid argument", Message: "read state references: " + err.Error(), Cause: err}
		}
		return usedReferences(values, refs), nil
	}
	keys := slices.Sorted(maps.Keys(named))
	total := 0
	for i, key := range keys {
		switch {
		case strings.TrimSpace(key) == "":
			return invalidArgumentf("asset reference must not be empty or whitespace")
		case !utf8.ValidString(key):
			return invalidArgumentf("asset reference must be valid UTF-8")
		case len(key) > maxReferenceBytes:
			return invalidArgumentf("asset reference exceeds %d bytes", maxReferenceBytes)
		case overlaps(key, keys[:i]):
			return invalidArgumentf("asset references must not be substrings of one another: %q", key)
		}
		total += len(key)
		if total > maxTotalReferenceBytes {
			return invalidArgumentf("asset references together exceed %d bytes", maxTotalReferenceBytes)
		}
	}
	used, err := references(keys)
	if err != nil {
		return err
	}
	r.Assets = make(map[string]wireAsset)
	refsByImage := make(map[[sha256.Size]byte]string)
	for _, key := range keys {
		file, err := checkImage(named[key], fmt.Sprintf("asset %q", key))
		if err != nil {
			return err
		}
		// NOTE: TypeSafe requires each named asset to own its own multipart part, even for identical bytes.
		r.addUpload(key, file)
		if len(indices) > 0 && used[key] {
			refsByImage[sha256.Sum256(file.Data)] = key
		}
	}
	reserved = append(reserved, r.Model)
	reserved = append(reserved, keys...)
	reserved = append(reserved, segments...)
	for _, i := range indices {
		file, ok := fantasy.AsMessagePart[fantasy.FilePart](input[i])
		if !ok {
			return &fantasy.Error{Title: "internal error", Message: fmt.Sprintf("input part %d: expected a file part, got %T", i, input[i])}
		}
		file, err := checkImage(file, fmt.Sprintf("input part %d", i))
		if err != nil {
			return err
		}
		sum := sha256.Sum256(file.Data)
		ref, ok := refsByImage[sum]
		if !ok {
			ref, err = assetReference(sum, reserved)
			if err != nil {
				return err
			}
			total += len(ref)
			if total > maxTotalReferenceBytes {
				return invalidArgumentf("asset references together exceed %d bytes", maxTotalReferenceBytes)
			}
			r.addUpload(ref, file)
			reserved = append(reserved, ref)
			refsByImage[sum] = ref
		}
		segments[i] = ref
	}
	if len(indices) > 0 {
		r.State, _ = json.Marshal(strings.Join(segments, "\n\n"))
		if len(keys) > 0 {
			used, err = references(slices.Collect(maps.Keys(r.Assets)))
			if err != nil {
				return err
			}
		}
	}
	for _, key := range keys {
		if !used[key] {
			return invalidArgumentf("asset %q is not referenced in state or questions", key)
		}
	}
	return nil
}

func (r *wireRequest) addUpload(ref string, file fantasy.FilePart) {
	r.Assets[ref] = wireAsset{Type: "image", Part: imagePartName(len(r.uploads))}
	r.uploads = append(r.uploads, file)
}

func imagePartName(i int) string { return "image-" + strconv.Itoa(i) }

func (r *wireRequest) encode() ([]byte, string, error) {
	data, err := json.Marshal(r)
	if err != nil {
		return nil, "", &fantasy.Error{Title: "invalid argument", Message: "encode request: " + err.Error(), Cause: err}
	}
	if len(data) > maxRequestBodyBytes {
		return nil, "", invalidArgumentf("request body exceeds TypeSafe's documented limit of 32 MiB")
	}
	if len(r.uploads) == 0 {
		return data, "application/json", nil
	}
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	writePart := func(disposition, mediaType string, data []byte) error {
		header := textproto.MIMEHeader{}
		header.Set("Content-Disposition", disposition)
		header.Set("Content-Type", mediaType)
		part, err := w.CreatePart(header)
		if err != nil {
			return err
		}
		if len(data) > maxRequestBodyBytes-body.Len() {
			return invalidArgumentf("multipart body exceeds TypeSafe's documented limit of 32 MiB")
		}
		_, err = part.Write(data)
		return err
	}
	if err := writePart(`form-data; name="request"`, "application/json", data); err != nil {
		return nil, "", err
	}
	for i, file := range r.uploads {
		name := imagePartName(i)
		if err := writePart(multipart.FileContentDisposition(name, name), file.MediaType, file.Data); err != nil {
			return nil, "", err
		}
	}
	if err := w.Close(); err != nil {
		return nil, "", err
	}
	if body.Len() > maxRequestBodyBytes {
		return nil, "", invalidArgumentf("multipart body exceeds TypeSafe's documented limit of 32 MiB")
	}
	return body.Bytes(), w.FormDataContentType(), nil
}
