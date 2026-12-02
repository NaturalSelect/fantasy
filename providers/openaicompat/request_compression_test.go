package openaicompat

import (
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func TestRequestCompressionLevel(t *testing.T) {
	t.Parallel()

	t.Run("a valid level is accepted", func(t *testing.T) {
		t.Parallel()
		_, err := New(
			WithRequestCompression(fantasy.RequestEncodingZstd),
			WithRequestCompressionLevel(fantasy.RequestEncodingZstd, "best"),
		)
		require.NoError(t, err)
	})

	t.Run("New rejects a level the encoding does not accept", func(t *testing.T) {
		t.Parallel()
		_, err := New(
			WithRequestCompression(),
			WithRequestCompressionLevel(EncodingGzip, "10"),
		)

		var fantasyErr *fantasy.Error
		require.ErrorAs(t, err, &fantasyErr)
		require.Equal(t, "invalid argument", fantasyErr.Title)
	})
}
