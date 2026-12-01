"""Connections to the model that judges clips. A chat function takes the messages built by
prompt.py and an answer schema, and returns the reply text plus usage.

- `openrouter_chat`: the hosted model the app uses, restricted to zero-data-retention providers
  that are never swapped for another. It must only ever receive face-blurred images.
- `ollama_chat`: a model served locally by Ollama (install the `local` extra). Not used by the app
  today; kept for running the judge without sending anything off the machine.
"""

import base64
import os
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

OLLAMA_MODEL = "gemma4:12b-it-q4_K_M"  # the quantized tag: the plain gemma4:12b tag rejected structured output
TOKENS_PER_IMAGE = 258  # Gemma's measured cost of one image, for 1024x576 and 768x768 alike
PROMPT_TOKENS = 1400

# A chat function takes Ollama-style messages (images as file paths), a pydantic schema and a seed,
# and returns the reply text plus usage: input_tokens, output_tokens, and cost in USD where billed.
# A message may instead hold "parts", a list of {"text": ...} and {"image": path} in order, so a
# label can sit just before each image.
Chat = Callable[..., tuple[str, dict]]


def _from_parts(m: dict) -> dict:
    """Ollama takes images per message, not between text: labels are joined, images kept in order."""
    if "parts" not in m:
        return m
    return {
        "role": m["role"],
        "content": "\n".join(p["text"] for p in m["parts"] if "text" in p),
        "images": [p["image"] for p in m["parts"] if "image" in p],
    }


def ollama_chat(model: str = OLLAMA_MODEL) -> Chat:
    """A model served by a local Ollama. Needs the optional `ollama` package (`uv sync --extra local`)."""
    import ollama

    def chat(messages, schema, seed=42):
        messages = [_from_parts(m) for m in messages]
        need = sum(len(m.get("images", [])) for m in messages) * TOKENS_PER_IMAGE + PROMPT_TOKENS
        num_ctx = next(c for c in (4096, 8192, 16384, 32768) if c >= need)
        r = ollama.chat(
            model=model,
            messages=messages,
            format=schema.model_json_schema(),
            options={"num_ctx": num_ctx, "temperature": 0, "seed": seed},
            think=False,
        )
        return r.message.content, {
            "input_tokens": r.prompt_eval_count or 0,
            "output_tokens": r.eval_count or 0,
            "cost": 0.0,
        }

    return chat


OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl"
# Zero-data-retention providers of this model that take JSON-schema output and many images per
# request, and whether each supports a seed. Others serving the model took one image per request
# when checked (2026-11). Requests never fall back to a provider outside the configured list.
PROVIDER_SEED = {"together": False, "deepinfra": True}
OPENROUTER_PROVIDERS = ["together"]
RATE_LIMIT_WAITS = (15, 30, 60, 120, 240)  # seconds; providers rate-limit this model at busy times
OPENROUTER_MAX_TOKENS = 8000  # answers use about 2,500 with reasoning; one ran to the limit with blank lines


def openrouter_key() -> str:
    return os.environ.get("OPENROUTER_API_KEY") or (Path.home() / ".config" / "openrouter" / "key").read_text().strip()


@lru_cache(maxsize=256)
def _data_url(path: str) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def openrouter_chat(
    model: str = OPENROUTER_MODEL,
    providers: list[str] = OPENROUTER_PROVIDERS,
    temperature: float = 0.0,
    top_p: float | None = None,
    reasoning_tokens: int | None = None,
    json_schema: dict | None = None,
    send_seed: bool = True,
) -> Chat:
    """Hosted model through OpenRouter, restricted to zero-data-retention providers. Only send
    face-blurred images. Defaults are greedy decoding with the provider's default reasoning; `json_schema`
    replaces the schema's own JSON schema, for providers that reject $ref or maxItems. `send_seed`
    False is for providers without seed support (see PROVIDER_SEED): answers are then not repeatable."""
    headers = {"Authorization": f"Bearer {openrouter_key()}"}

    def to_openai(m):
        if "parts" in m:
            return {
                "role": m["role"],
                "content": [
                    {"type": "text", "text": p["text"]}
                    if "text" in p
                    else {"type": "image_url", "image_url": {"url": _data_url(p["image"])}}
                    for p in m["parts"]
                ],
            }
        if not m.get("images"):
            return {"role": m["role"], "content": m["content"]}
        return {
            "role": m["role"],
            "content": [{"type": "text", "text": m["content"]}]
            + [{"type": "image_url", "image_url": {"url": _data_url(p)}} for p in m["images"]],
        }

    def post(body):
        for wait in (*RATE_LIMIT_WAITS, None):
            r = httpx.post(f"{OPENROUTER_URL}/chat/completions", headers=headers, json=body, timeout=300)
            if r.status_code not in (429, 500, 502, 503) or wait is None:
                break
            time.sleep(wait)
        if r.status_code >= 400:
            raise RuntimeError(f"OpenRouter HTTP {r.status_code}: {r.text[:1000]}")
        d = r.json()
        if "error" in d:
            raise RuntimeError(f"OpenRouter error: {d['error']}")
        return d

    def chat(messages, schema, seed=42):
        body = {
            "model": model,
            "messages": [to_openai(m) for m in messages],
            "temperature": temperature,
            "max_tokens": OPENROUTER_MAX_TOKENS,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": json_schema or schema.model_json_schema(),
                },
            },
            "provider": {
                "order": providers,
                "allow_fallbacks": False,
                "zdr": True,
                "data_collection": "deny",
                "require_parameters": True,
            },
            "usage": {"include": True},
        }
        if top_p is not None:
            body["top_p"] = top_p
        if reasoning_tokens is not None:
            body["reasoning"] = {"max_tokens": reasoning_tokens}
        usage: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "retried": False}
        # A cut-off or invalid answer is asked once more with another seed; +100 keeps it clear of
        # the next vote's seed.
        for s in (seed, seed + 100):
            d = post({**body, "seed": s} if send_seed else body)
            u, choice = d["usage"], d["choices"][0]
            content = choice["message"]["content"] or ""
            usage = {
                "input_tokens": usage["input_tokens"] + u["prompt_tokens"],
                "output_tokens": usage["output_tokens"] + u["completion_tokens"],
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "cost": usage["cost"] + (u.get("cost") or 0.0),
                "provider": d.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "retried": s != seed,
            }
            try:
                schema.model_validate_json(content)
                break
            except ValueError:
                continue
        return content, usage

    return chat


def openrouter_balance() -> dict:
    """Credit bought and spent so far on the OpenRouter account, in USD."""
    d = httpx.get(
        f"{OPENROUTER_URL}/credits", headers={"Authorization": f"Bearer {openrouter_key()}"}, timeout=30
    ).json()["data"]
    return {
        "bought": d["total_credits"],
        "spent": round(d["total_usage"], 4),
        "left": round(d["total_credits"] - d["total_usage"], 4),
    }
