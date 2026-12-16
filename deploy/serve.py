"""OpenAI-compatible server for Electron-Coder (GGUF, llama.cpp).

Lets any OpenAI-style client — including OpenCode — talk to the local model:

    pip install llama-cpp-python fastapi uvicorn
    python deploy/serve.py --model deploy/electron-coder-1.7b-Q4_K_M.gguf --port 8000

Then point a client at http://localhost:8000/v1 (api key can be any string).

Supports /v1/models, /v1/chat/completions (streaming and non-streaming), and /health.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from llama_cpp import Llama

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

app = FastAPI(title="Electron-Coder")
llm: Llama | None = None
MODEL_NAME = "electron-coder-1.7b"


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[Message]
    temperature: float = 0.6
    top_p: float = 0.9
    max_tokens: int = 1024
    stream: bool = False


def render(messages: list[Message]) -> str:
    text = "".join(f"{IM_START}{m.role}\n{m.content}{IM_END}\n" for m in messages)
    return text + f"{IM_START}assistant\n"


def chunk(delta: dict, finish: str | None = None) -> str:
    payload = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "electron"}]}


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    assert llm is not None, "model not loaded"
    prompt = render(req.messages)
    if req.stream:
        def gen():
            yield chunk({"role": "assistant", "content": ""})
            for part in llm(
                prompt, max_tokens=req.max_tokens, temperature=req.temperature, top_p=req.top_p,
                stop=[IM_END, IM_START], stream=True,
            ):
                piece = part["choices"][0]["text"]
                if piece:
                    yield chunk({"content": piece})
            yield chunk({}, finish="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    out = llm(
        prompt, max_tokens=req.max_tokens, temperature=req.temperature, top_p=req.top_p,
        stop=[IM_END, IM_START],
    )
    text = out["choices"][0]["text"]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": out["usage"]["prompt_tokens"],
            "completion_tokens": out["usage"]["completion_tokens"],
            "total_tokens": out["usage"]["total_tokens"],
        },
    }


def main() -> None:
    global llm, MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--n-threads", type=int, default=8)
    args = ap.parse_args()

    MODEL_NAME = args.model.rsplit("/", 1)[-1].replace(".gguf", "")
    print(f"[serve] loading {args.model} (ctx={args.n_ctx}, threads={args.n_threads})")
    llm = Llama(model_path=args.model, n_ctx=args.n_ctx, n_threads=args.n_threads, verbose=False)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
