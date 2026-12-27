# Fantasy

<p>
  <img width="475" alt="The Charm Fantasy logo" src="https://github.com/user-attachments/assets/b22c5862-792a-44c1-bc98-55a2e46c8fb9" /><br>
  <a href="https://github.com/charmbracelet/fantasy/releases"><img src="https://img.shields.io/github/release/charmbracelet/fantasy.svg" alt="Latest Release"></a>
  <a href="https://pkg.go.dev/charm.land/fantasy?tab=doc"><img src="https://godoc.org/charm.land/fantasy?status.svg" alt="GoDoc"></a>
  <a href="https://github.com/charmbracelet/fantasy/actions"><img src="https://github.com/charmbracelet/fantasy/actions/workflows/build.yml/badge.svg?branch=main" alt="Build Status"></a>
</p>

Build AI agents with Go. Multi-provider, multi-model, one API.

1. Choose a model and provider
2. Add some tools
3. Compile to native machine code and let it rip


```go
import "charm.land/fantasy"
import "charm.land/fantasy/providers/openrouter"

// Choose your fave provider.
provider, err := openrouter.New(openrouter.WithAPIKey(myHotKey))
if err != nil {
	fmt.Fprintln(os.Stderr, "Whoops:", err)
	os.Exit(1)
}

ctx := context.Background()

// Pick your fave model.
model, err := provider.LanguageModel(ctx, "moonshotai/kimi-k2")
if err != nil {
	fmt.Fprintln(os.Stderr, "Dang:", err)
	os.Exit(1)
}

// Make your own tools.
cuteDogTool := fantasy.NewAgentTool(
  "cute_dog_tool",
  "Provide up-to-date info on cute dogs.",
  fetchCuteDogInfoFunc,
)

// Equip your agent.
agent := fantasy.NewAgent(
  model,
  fantasy.WithSystemPrompt("You are a moderately helpful, dog-centric assistant."),
  fantasy.WithTools(cuteDogTool),
)

// Put that agent to work!
const prompt = "Find all the cute dogs in Silver Lake, Los Angeles."
result, err := agent.Generate(ctx, fantasy.AgentCall{Prompt: prompt})
if err != nil {
    fmt.Fprintln(os.Stderr, "Oof:", err)
    os.Exit(1)
}
fmt.Println(result.Response.Content.Text())
```

🍔 For the full implementation and more [see the examples directory](https://github.com/charmbracelet/fantasy/tree/main/examples).

## Multi-model? Multi-provider?

Yeah! Fantasy is designed to support a wide variety of providers and models under a single API. While many providers such as Microsoft Azure, Amazon Bedrock, and OpenRouter have dedicated packages in Fantasy, many others work just fine with `openaicompat`, the generic OpenAI-compatible layer. That said, if you find a provider that’s not compatible and needs special treatment, please let us know in an issue (or open a PR).

For image generation and editing, decision models, or embeddings, type-assert a `fantasy.Provider` to `fantasy.ImageModelProvider`, `fantasy.DecisionModelProvider`, or `fantasy.EmbeddingModelProvider`, respectively. OpenAI supports images and embeddings, [Google](providers/google/README.md) supports all three, and [TypeSafe](providers/typesafe/README.md) supports decisions. OpenAI-derived providers like [Azure](providers/azure/README.md) inherit the image and embedding interfaces, but calls only work if the backend serves the corresponding endpoint. OpenRouter does not offer image generation through Fantasy. Google decision and embedding models also accept `FileURLPart`.

### Language model attachments

Use `fantasy.FilePart` for bytes or `fantasy.FileURLPart` for a URL. Set `MediaType` on both. Fantasy forwards URLs to the provider without downloading them. If an adapter can’t send an attachment, it skips that part and returns a warning.

The table shows what Fantasy sends in user messages. The model and backend must also support the input. In particular, check audio support before using the Responses API on Azure or an OpenAI-compatible backend.

| Provider | Bytes | By URL |
|---|---|---|
| OpenAI, Azure, `openaicompat` via Chat Completions | Images, PDF, text, WAV, MP3 | Images |
| OpenAI, Azure, `openaicompat` via Responses | Images, PDF, WAV, MP3, M4A, WebM audio, Ogg audio | Images, PDF |
| Anthropic | Images, PDF, text | Images, PDF |
| Bedrock, Claude on Vertex | Images, PDF, text | None |
| Google Gemini | Passed through to the model | Passed through to the service |
| OpenRouter | Images, PDF, WAV, MP3 | Images |
| Vercel | Images, PDF, WAV, MP3 | Images |
| Kronk | Images | None |

For M4A audio on Responses, use `audio/mp4`. Send audio as bytes, not a remote URL. Chat Completions sends text files as plain text without the filename.

`AgentCall.Files` takes bytes only. To include a URL, put it alongside the text in `AgentCall.Messages`:

```go
result, err := agent.Generate(ctx, fantasy.AgentCall{
    Messages: []fantasy.Message{{
        Role: fantasy.MessageRoleUser,
        Content: []fantasy.MessagePart{
            fantasy.TextPart{Text: "Describe this photo."},
            fantasy.FileURLPart{URL: photoURL, MediaType: "image/jpeg"},
        },
    }},
})
```

## Work in Progress

We built Fantasy to power [Crush](https://github.com/charmbracelet/crush), a hot coding agent for glamourously invincible development. Some language models can take audio as input, but Fantasy does not yet offer dedicated audio models.

For things you’d like to see supported, PRs are welcome.

## Whatcha think?

We’d love to hear your thoughts on this project. Need help? We gotchu. You can find us on:

- [Slack](https://charm.land/slack)
- [Discord][discord]
- [Twitter](https://twitter.com/charmcli)
- [The Fediverse](https://mastodon.social/@charmcli)
- [Bluesky](https://bsky.app/profile/charm.land)

[discord]: https://charm.land/discord

---

Part of [Charm](https://charm.land).

<a href="https://charm.land/"><img alt="The Charm logo" src="https://stuff.charm.sh/charm-banner-next.jpg" width="400"></a>

Charm热爱开源 • Charm loves open source
