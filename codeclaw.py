#!/usr/bin/env python3
"""CodeClaw - OpenAI-compatible API wrapper for Claude Code CLI.

Exposes Claude Code's agentic capabilities through a standard
OpenAI chat completions API. Designed for use with OpenClaw
and other OpenAI-compatible clients.

Configuration (environment variables):
  CODECLAW_HOST             Bind address           (default: 0.0.0.0)
  CODECLAW_PORT             Port                   (default: 8080)
  CODECLAW_CLAUDE_CMD       Claude CLI binary       (default: claude)
  CODECLAW_CLAUDE_MODEL     Model flag for Claude   (default: unset)
  CODECLAW_WORKING_DIR      CWD for Claude process  (default: .)
  CODECLAW_MODEL_NAME       Advertised model name   (default: claude-code)
  CODECLAW_TIMEOUT          Request timeout secs    (default: 300)
  CODECLAW_MAX_CONCURRENT   Max parallel requests   (default: 5)
  CODECLAW_PERMISSION_MODE  --permission-mode value (default: unset)
  CODECLAW_EXTRA_FLAGS      Extra CLI flags, spaces (default: unset)
"""

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CLAUDE_CMD = os.environ.get("CODECLAW_CLAUDE_CMD", "claude")
CLAUDE_MODEL = os.environ.get("CODECLAW_CLAUDE_MODEL", "")
WORKING_DIR = os.environ.get("CODECLAW_WORKING_DIR", os.getcwd())
MODEL_NAME = os.environ.get("CODECLAW_MODEL_NAME", "claude-code")
HOST = os.environ.get("CODECLAW_HOST", "0.0.0.0")
PORT = int(os.environ.get("CODECLAW_PORT", "8080"))
TIMEOUT = int(os.environ.get("CODECLAW_TIMEOUT", "300"))
MAX_CONCURRENT = int(os.environ.get("CODECLAW_MAX_CONCURRENT", "50"))
PERMISSION_MODE = os.environ.get("CODECLAW_PERMISSION_MODE", "bypassPermissions")
EXTRA_FLAGS = (
    os.environ.get("CODECLAW_EXTRA_FLAGS", "").split()
    if os.environ.get("CODECLAW_EXTRA_FLAGS")
    else []
)

logger = logging.getLogger("codeclaw")

_semaphore: asyncio.Semaphore
_active_processes: set[asyncio.subprocess.Process] = set()

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _semaphore
    _semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    logger.info("CodeClaw v1.0.0 starting")
    logger.info("  claude cmd      : %s", CLAUDE_CMD)
    logger.info("  claude model    : %s", CLAUDE_MODEL or "(default)")
    logger.info("  working dir     : %s", WORKING_DIR)
    logger.info("  advertised model: %s", MODEL_NAME)
    logger.info("  listen          : %s:%s", HOST, PORT)
    logger.info("  timeout         : %ss", TIMEOUT)
    logger.info("  max concurrent  : %s", MAX_CONCURRENT)
    yield
    for proc in list(_active_processes):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


app = FastAPI(title="CodeClaw", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request model (lenient – ignores unknown fields from OpenClaw)
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str
    content: Optional[str | list] = None
    tool_calls: Optional[list] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_NAME
    messages: list[ChatMessage] = []
    stream: bool = True
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    tools: Optional[list] = None
    tool_choice: Optional[str | dict] = None
    stream_options: Optional[dict] = None

    model_config = {"extra": "allow"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_text(content) -> str:
    """Pull plain text from a message's content (string or content-blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def _build_prompt(messages: list[ChatMessage]) -> tuple[str, Optional[str]]:
    """Convert OpenAI-style messages into (prompt, append_system_prompt).

    Strategy:
      - System/developer messages  → appended to Claude Code's own system prompt
      - Conversation history        → also appended as context
      - Last user message           → sent as the actual CLI prompt
    This preserves Claude Code's built-in agentic system prompt.
    """
    system_parts: list[str] = []
    conversation: list[tuple[str, str]] = []

    for msg in messages:
        text = _extract_text(msg.content)
        if msg.role in ("system", "developer"):
            if text:
                system_parts.append(text)
        elif msg.role == "user":
            conversation.append(("User", text))
        elif msg.role == "assistant":
            if text:
                conversation.append(("Assistant", text))
        elif msg.role == "tool":
            conversation.append(("Tool Result", text))

    if not conversation:
        return "", "\n\n".join(system_parts) or None

    # Last user message becomes the direct prompt
    prompt = ""
    history_end = len(conversation)
    for i in range(len(conversation) - 1, -1, -1):
        if conversation[i][0] == "User":
            prompt = conversation[i][1]
            history_end = i
            break

    if not prompt:
        prompt = "\n\n".join(f"{role}: {text}" for role, text in conversation)
        history_end = 0

    # Build the context that gets appended to Claude Code's system prompt
    ctx: list[str] = []
    if system_parts:
        ctx.append("=== Additional instructions ===\n" + "\n\n".join(system_parts))

    history = conversation[:history_end]
    if history:
        formatted = "\n\n".join(f"{role}: {text}" for role, text in history)
        ctx.append("=== Conversation history ===\n" + formatted)

    if ctx:
        ctx.append("Respond to the user's latest message.")

    append_system = "\n\n".join(ctx) if ctx else None
    return prompt, append_system


def _sse_chunk(
    chunk_id: str,
    model: str,
    delta: dict,
    finish_reason: Optional[str] = None,
) -> str:
    """Format one SSE line in OpenAI ChatCompletionChunk format."""
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload)}\n\n"


# ---------------------------------------------------------------------------
# Core: spawn Claude Code and stream its output
# ---------------------------------------------------------------------------


async def _stream_claude(
    messages: list[ChatMessage],
    model: str,
) -> AsyncGenerator[str, None]:
    """Spawn a Claude Code CLI process and yield OpenAI SSE chunks."""
    prompt, append_system = _build_prompt(messages)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    # Assemble CLI command
    cmd: list[str] = [
        CLAUDE_CMD,
        "-p",
        "--output-format", "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--no-session-persistence",
    ]
    if append_system:
        cmd.extend(["--append-system-prompt", append_system])
    if CLAUDE_MODEL:
        cmd.extend(["--model", CLAUDE_MODEL])
    if PERMISSION_MODE:
        cmd.extend(["--permission-mode", PERMISSION_MODE])
    cmd.extend(EXTRA_FLAGS)

    # First SSE chunk: role announcement
    yield _sse_chunk(chunk_id, model, {"role": "assistant"})

    process: Optional[asyncio.subprocess.Process] = None
    try:
        await _semaphore.acquire()
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=WORKING_DIR,
            )
            _active_processes.add(process)

            # Feed prompt and close stdin
            assert process.stdin is not None
            process.stdin.write(prompt.encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()

            turn_count = 0
            deadline = asyncio.get_event_loop().time() + TIMEOUT

            assert process.stdout is not None
            while True:
                remaining = deadline - asyncio.get_event_loop().time()
                if remaining <= 0:
                    yield _sse_chunk(chunk_id, model, {"content": "\n\n[timeout]"})
                    break

                try:
                    raw = await asyncio.wait_for(
                        process.stdout.readline(),
                        timeout=min(remaining, 30),
                    )
                except asyncio.TimeoutError:
                    if process.returncode is not None:
                        break
                    continue

                if not raw:  # EOF
                    break

                line = raw.decode("utf-8").strip()
                if not line:
                    continue

                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")

                if etype == "stream_event":
                    inner = event.get("event", {})
                    inner_type = inner.get("type")

                    if inner_type == "message_start":
                        turn_count += 1
                        if turn_count > 1:
                            yield _sse_chunk(chunk_id, model, {"content": "\n\n"})

                    elif inner_type == "content_block_delta":
                        delta = inner.get("delta", {})
                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            if text:
                                yield _sse_chunk(
                                    chunk_id, model, {"content": text}
                                )

                elif etype == "result":
                    break

        finally:
            _semaphore.release()
            if process is not None:
                _active_processes.discard(process)
                if process.returncode is None:
                    try:
                        process.kill()
                        await process.wait()
                    except ProcessLookupError:
                        pass

    except Exception as exc:
        logger.exception("Claude Code stream error")
        yield _sse_chunk(chunk_id, model, {"content": f"\n\n[error: {exc}]"})

    # Finish
    yield _sse_chunk(chunk_id, model, {}, finish_reason="stop")
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "codeclaw",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    req = ChatCompletionRequest(**body)

    if not req.messages:
        raise HTTPException(status_code=400, detail="messages is required")

    if req.stream:
        return StreamingResponse(
            _stream_claude(req.messages, req.model),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming: collect full response
    full_text = ""
    async for sse_line in _stream_claude(req.messages, req.model):
        if sse_line.startswith("data: [DONE]"):
            break
        if sse_line.startswith("data: "):
            try:
                chunk = json.loads(sse_line[6:])
                content = chunk["choices"][0]["delta"].get("content")
                if content:
                    full_text += content
            except (json.JSONDecodeError, KeyError, IndexError):
                pass

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": full_text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
