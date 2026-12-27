package vercel

import (
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func TestUserAudioFiles(t *testing.T) {
	t.Parallel()

	prompt := fantasy.Prompt{fantasy.NewUserMessage(
		"transcribe",
		fantasy.FilePart{MediaType: "audio/wav", Data: []byte{1, 2, 3}},
		fantasy.FilePart{MediaType: "audio/mp3", Data: []byte{4, 5, 6}},
	)}
	messages, warnings := ToPrompt(prompt, Name, "gpt-4o-audio-preview")
	require.Empty(t, warnings)
	require.Len(t, messages, 1)
	parts := messages[0].OfUser.Content.OfArrayOfContentParts
	require.Len(t, parts, 3)
	require.Equal(t, "part-1.wav", parts[1].OfFile.File.Filename.Value)
	require.Equal(t, "data:audio/wav;base64,AQID", parts[1].OfFile.File.FileData.Value)
	require.Equal(t, "part-2.mp3", parts[2].OfFile.File.Filename.Value)
	require.Equal(t, "data:audio/mpeg;base64,BAUG", parts[2].OfFile.File.FileData.Value)
}

func TestIsVertexUpstream(t *testing.T) {
	tests := []struct {
		provider string
		want     bool
	}{
		{`"vertex"`, true},
		{`"google"`, false},
		{`"openai"`, false},
		{"", false},
		{"vertex", true}, // defensive: already-unquoted value
	}
	for _, tc := range tests {
		if got := isVertexUpstream(tc.provider); got != tc.want {
			t.Errorf("isVertexUpstream(%q) = %v, want %v", tc.provider, got, tc.want)
		}
	}
}
