"""LLM backends: in-process llama.cpp, or any OpenAI-compatible local server."""

from __future__ import annotations

import json

from . import models


class LLM:
    def __init__(self, model: str = models.DEFAULT_LLM, url: str | None = None, url_model: str | None = None,
                 ctx: int = 16384, threads: int | None = None):
        self.url, self.url_model = url, url_model
        if url:
            import requests

            self.http = requests.Session()
            return
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise SystemExit(
                "No local LLM runtime. Install with the extra:  pip install 'threads-pipeline[llm]'\n"
                "or point at a running server:  --llm-url http://localhost:11434/v1 --llm-name qwen3:4b"
            ) from e
        path = models.llm_file(model)
        self.llama = Llama(model_path=str(path), n_ctx=ctx, n_threads=threads, verbose=False)

    def json(self, system: str, user: str, schema: dict, max_tokens: int = 700) -> tuple[dict, str]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.url:
            r = self.http.post(
                self.url.rstrip("/") + "/chat/completions",
                json={
                    "model": self.url_model or "default",
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": max_tokens,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "result", "schema": schema}},
                },
                timeout=600,
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
        else:
            r = self.llama.create_chat_completion(
                messages=messages,
                response_format={"type": "json_object", "schema": schema},
                temperature=0.2,
                max_tokens=max_tokens,
            )
            text = r["choices"][0]["message"]["content"]
        try:
            return json.loads(text), text
        except json.JSONDecodeError:
            return {}, text
