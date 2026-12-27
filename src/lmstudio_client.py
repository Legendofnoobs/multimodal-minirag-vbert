"""OpenAI-compatible client wrapper for LM Studio chat and embeddings."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
from openai import AsyncOpenAI, OpenAI

import config


def list_lmstudio_models(base_url: str = config.LMSTUDIO_BASE_URL, timeout: float = 5.0) -> list[str]:
    """Query GET /v1/models on LM Studio and return model IDs."""
    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {config.LMSTUDIO_API_KEY}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m["id"] for m in data.get("data", []) if "id" in m]


def detect_models(base_url: str = config.LMSTUDIO_BASE_URL) -> dict[str, str]:
    """Auto-detect chat and embedding model IDs from LM Studio."""
    model_ids = list_lmstudio_models(base_url=base_url)
    embed_keywords = ("embed", "bge", "nomic", "e5", "minilm", "gte", "jina-embed")
    skip_chat_keywords = ("phonon", "whisper", "tts", "audio", "speech", "rerank", "clip", "siglip")

    embed_model = ""
    chat_candidates: list[str] = []
    for mid in model_ids:
        low = mid.lower()
        if any(k in low for k in embed_keywords):
            if not embed_model:
                embed_model = mid
        elif not any(k in low for k in skip_chat_keywords):
            chat_candidates.append(mid)

    # Prefer well-known chat model families if multiple candidates exist
    preferred_chat = ("qwen", "llama", "mistral", "gemma", "phi", "deepseek", "gpt")
    chat_model = ""
    for cand in chat_candidates:
        if any(k in cand.lower() for k in preferred_chat):
            chat_model = cand
            break
    if not chat_model and chat_candidates:
        chat_model = chat_candidates[0]

    return {
        "base_url": base_url,
        "chat_model": chat_model,
        "embed_model": embed_model,
        "all_models": ", ".join(model_ids),
    }


def save_env_models(chat_model: str, embed_model: str, embed_dim: Optional[int] = None,
                    base_url: str = config.LMSTUDIO_BASE_URL) -> Path:
    """Persist detected LM Studio model settings to .env in the project root."""
    env_path = config.ROOT_DIR / ".env"
    lines = [
        f"LMSTUDIO_BASE_URL={base_url}",
        f"LMSTUDIO_API_KEY={config.LMSTUDIO_API_KEY}",
        f"LMSTUDIO_CHAT_MODEL={chat_model}",
        f"LMSTUDIO_EMBED_MODEL={embed_model}",
    ]
    if embed_dim is not None:
        lines.append(f"LMSTUDIO_EMBED_DIM={embed_dim}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_path


class LMStudioClient:
    """Wrapper around LM Studio's OpenAI-compatible chat and embedding endpoints."""

    def __init__(
        self,
        base_url: str = config.LMSTUDIO_BASE_URL,
        api_key: str = config.LMSTUDIO_API_KEY,
        chat_model: Optional[str] = None,
        embed_model: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.chat_model = chat_model or config.LMSTUDIO_CHAT_MODEL
        self.embed_model = embed_model or config.LMSTUDIO_EMBED_MODEL
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        self._aclient = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

    def is_available(self, timeout: float = 3.0) -> bool:
        try:
            list_lmstudio_models(base_url=self.base_url, timeout=timeout)
            return True
        except Exception:
            return False

    def auto_configure(self, save_to_env: bool = True) -> dict[str, str]:
        info = detect_models(self.base_url)
        if not self.chat_model and info["chat_model"]:
            self.chat_model = info["chat_model"]
        if not self.embed_model and info["embed_model"]:
            self.embed_model = info["embed_model"]
        if save_to_env and (self.chat_model or self.embed_model):
            dim = None
            if self.embed_model:
                try:
                    vec = self.embed(["dimension probe"])
                    dim = int(vec.shape[1])
                except Exception:
                    dim = None
            save_env_models(self.chat_model, self.embed_model, embed_dim=dim, base_url=self.base_url)
        return info

    def chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs: Any,
    ) -> str:
        if not self.chat_model:
            raise RuntimeError("LMSTUDIO_CHAT_MODEL is not configured. Start LM Studio and load a chat model.")
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            resp = self._client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=kwargs.pop("reasoning_effort", "none"),
                **kwargs,
            )
        except Exception:
            resp = self._client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
        return (resp.choices[0].message.content or "").strip()

    async def achat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: Optional[list[dict[str, str]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs: Any,
    ) -> str:
        if not self.chat_model:
            raise RuntimeError("LMSTUDIO_CHAT_MODEL is not configured. Start LM Studio and load a chat model.")
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})
        # Filter out MiniRAG-specific kwargs not accepted by OpenAI chat.completions
        for bad_key in ("hashing_kv", "keyword_extraction"):
            kwargs.pop(bad_key, None)
        resp = await self._aclient.chat.completions.create(
            model=self.chat_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        return (resp.choices[0].message.content or "").strip()

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.embed_model:
            raise RuntimeError("LMSTUDIO_EMBED_MODEL is not configured. Load an embedding model in LM Studio.")
        resp = self._client.embeddings.create(model=self.embed_model, input=texts)
        vecs = [d.embedding for d in sorted(resp.data, key=lambda x: x.index)]
        return np.asarray(vecs, dtype=np.float32)

    async def aembed(self, texts: list[str]) -> np.ndarray:
        if not self.embed_model:
            raise RuntimeError("LMSTUDIO_EMBED_MODEL is not configured. Load an embedding model in LM Studio.")
        resp = await self._aclient.embeddings.create(model=self.embed_model, input=texts)
        vecs = [d.embedding for d in sorted(resp.data, key=lambda x: x.index)]
        return np.asarray(vecs, dtype=np.float32)


if __name__ == "__main__":
    try:
        models = list_lmstudio_models()
        print("LM Studio models:", models)
        client = LMStudioClient()
        info = client.auto_configure(save_to_env=True)
        print("Auto-configured:", info)
    except (urllib.error.URLError, OSError) as exc:
        print(f"LM Studio unreachable at {config.LMSTUDIO_BASE_URL}: {exc}")
        raise SystemExit(1)
