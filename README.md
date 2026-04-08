# CodeClaw

> **Disclaimer:** This project is intended to be used with **self-hosted, non-Anthropic models** (e.g. Ollama) as the backend AI behind Claude Code. Routing requests to third-party AI services through Claude Code violates [Anthropic's Terms of Service](https://www.anthropic.com/terms). Make sure your Claude Code instance is configured to use a local/self-hosted model.

OpenAI-compatible API wrapper around the Claude Code CLI. Designed as a provider for OpenClaw and other OpenAI-compatible clients.

CodeClaw accepts standard chat completions requests and forwards them to Claude Code. Claude Code works with its full toolset (reading/writing files, running shell commands, etc.) and the text responses are streamed back as SSE.

## Prerequisites

- Python 3.10+
- [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) installed and configured (`claude` in PATH)
- Claude Code configured to use a **self-hosted model** (e.g. Ollama)

## Installation

```bash
git clone <repo-url> && cd CodeClaw
pip install -r requirements.txt
```

## Usage

```bash
python codeclaw.py
```

The server starts on `http://0.0.0.0:8080`.

## Configuration

All via environment variables:

| Variable | Default | Description |
|---|---|---|
| `CODECLAW_HOST` | `0.0.0.0` | Bind address |
| `CODECLAW_PORT` | `8080` | Port |
| `CODECLAW_CLAUDE_CMD` | `claude` | Path to the Claude CLI binary |
| `CODECLAW_CLAUDE_MODEL` | _(unset)_ | `--model` flag for Claude Code (e.g. your Ollama model name) |
| `CODECLAW_WORKING_DIR` | CWD | Working directory for Claude Code processes |
| `CODECLAW_MODEL_NAME` | `claude-code` | Model name advertised via `/v1/models` |
| `CODECLAW_TIMEOUT` | `300` | Request timeout in seconds |
| `CODECLAW_MAX_CONCURRENT` | `50` | Max parallel requests |
| `CODECLAW_PERMISSION_MODE` | `bypassPermissions` | Claude Code permission mode |
| `CODECLAW_EXTRA_FLAGS` | _(unset)_ | Additional CLI flags, space-separated |

### Example with custom configuration

```bash
CODECLAW_PORT=9000 \
CODECLAW_CLAUDE_MODEL=llama3 \
CODECLAW_WORKING_DIR=/home/user/projects \
python codeclaw.py
```

## API Endpoints

### `GET /health`

Health check. Returns `{"status": "ok"}`.

### `GET /v1/models`

Lists the available model. Used by OpenClaw for auto-discovery.

### `POST /v1/chat/completions`

Standard OpenAI chat completions endpoint. Supports both streaming (SSE) and non-streaming.

**Request:**
```json
{
  "model": "claude-code",
  "stream": true,
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain what this code does."}
  ]
}
```

**Streaming Response** (SSE):
```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"delta":{"content":"The code..."},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

## OpenClaw Configuration

Add to `openclaw.json` under `models.providers`:

```json
{
  "models": {
    "providers": {
      "codeclaw": {
        "baseUrl": "http://localhost:8080/v1",
        "apiKey": "unused",
        "api": "openai-completions",
        "models": [
          {
            "id": "claude-code",
            "name": "Claude Code",
            "reasoning": false,
            "input": ["text"],
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
            "contextWindow": 128000,
            "maxTokens": 8192
          }
        ]
      }
    }
  },
  "agents": {
    "defaults": {
      "model": { "primary": "codeclaw/claude-code" }
    }
  }
}
```

## How It Works

1. OpenClaw sends a chat completions request with the full message history
2. CodeClaw extracts the last user message as the prompt and the history as context
3. A `claude -p --output-format stream-json` process is spawned
4. Claude Code works agentically (reads files, runs commands, etc.)
5. Text responses are streamed back as OpenAI-compatible SSE chunks
6. The process is cleaned up after completion

Each request is stateless -- no sessions are stored server-side. The conversation history comes entirely from the client.

## Testing

```bash
# Health check
curl http://localhost:8080/health

# Streaming
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"claude-code","stream":true,"messages":[{"role":"user","content":"Hello!"}]}'

# Non-streaming
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"claude-code","stream":false,"messages":[{"role":"user","content":"What is 2+2?"}]}'
```
