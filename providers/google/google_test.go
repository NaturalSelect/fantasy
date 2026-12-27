package google

import (
	"net/http"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func TestToGooglePrompt_FileURL(t *testing.T) {
	t.Parallel()

	prompt := fantasy.Prompt{
		{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{
			fantasy.TextPart{Text: "describe"},
			fantasy.FileURLPart{URL: "https://example.com/photo.jpg", MediaType: "image/jpeg"},
			fantasy.FilePart{Data: []byte{1, 2}, MediaType: "audio/wav"},
		}},
		{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{
			&fantasy.FileURLPart{URL: "gs://bucket/clip.mp4", MediaType: "video/mp4"},
		}},
	}
	_, contents, warnings := toGooglePrompt(prompt, false)
	require.Empty(t, warnings)
	require.Len(t, contents, 2)
	require.Len(t, contents[0].Parts, 3)
	require.Equal(t, "describe", contents[0].Parts[0].Text)
	image := contents[0].Parts[1]
	require.Nil(t, image.InlineData)
	require.Equal(t, "https://example.com/photo.jpg", image.FileData.FileURI)
	require.Equal(t, "image/jpeg", image.FileData.MIMEType)
	require.Equal(t, []byte{1, 2}, contents[0].Parts[2].InlineData.Data)
	require.Len(t, contents[1].Parts, 1)
	video := contents[1].Parts[0]
	require.Nil(t, video.InlineData)
	require.Equal(t, "gs://bucket/clip.mp4", video.FileData.FileURI)
	require.Equal(t, "video/mp4", video.FileData.MIMEType)
}

func TestLanguageModel_EnvironmentVertex(t *testing.T) {
	t.Setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")
	t.Setenv("GOOGLE_CLOUD_PROJECT", "test-project")
	t.Setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
	t.Setenv("GOOGLE_API_KEY", "")
	t.Setenv("GEMINI_API_KEY", "")
	server, recorder := newDecisionTestServer(t, http.StatusOK, map[string]any{
		"candidates":    []any{map[string]any{"content": map[string]any{"parts": []any{map[string]any{"text": "ok"}}}, "finishReason": "STOP"}},
		"usageMetadata": map[string]int{"candidatesTokenCount": 4, "thoughtsTokenCount": 2},
	})
	p, err := New(WithBaseURL(server.URL), WithSkipAuth(true))
	require.NoError(t, err)
	model, err := p.LanguageModel(t.Context(), "gemini-test")
	require.NoError(t, err)
	response, err := model.Generate(t.Context(), fantasy.Call{Prompt: fantasy.Prompt{
		{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{
			fantasy.ToolCallPart{ToolCallID: "call-1", ToolName: "lookup", Input: `{"word":"sky"}`},
		}},
	}})
	require.NoError(t, err)
	contents := recorder.only(t).body["contents"].([]any)
	parts := contents[0].(map[string]any)["parts"].([]any)
	call := parts[0].(map[string]any)["functionCall"].(map[string]any)
	require.Equal(t, "lookup", call["name"])
	require.NotContains(t, call, "id")
	require.Equal(t, int64(6), response.Usage.OutputTokens)
}
