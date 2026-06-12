"""LLM client wrapper supporting OpenAI SDK, LiteLLM, and vLLM."""

import os
import re
import time
from dataclasses import dataclass, field
from http.cookiejar import CookieJar
from typing import Any, Dict, List, Optional, Tuple

import httpx
import json_repair
from dotenv import load_dotenv
from openai import OpenAI

from src.tracking import track_api_response

load_dotenv()

SUPPORTED_LLM_PROVIDERS = ("openai", "litellm", "vllm")
OPENAI_COMPAT_PROVIDERS = ("openai", "vllm")
JSON_MODE_PROVIDERS = ("openai", "litellm")

DEFAULT_VLLM_API_BASE = "http://127.0.0.1:8000/v1"
DEFAULT_VLLM_API_KEY = "EMPTY"


class _NullCookieJar(CookieJar):
    """Ignore Set-Cookie so proxy cookies don't grow across reused API calls."""

    def extract_cookies(self, response, request):  # noqa: ARG002
        pass

    def set_cookie(self, cookie):  # noqa: ARG002
        pass


def _openai_http_client() -> httpx.Client:
    return httpx.Client(cookies=_NullCookieJar())


def _normalize_openai_api_base(api_base: str) -> str:
    """Ensure base URL works with the OpenAI SDK (…/v1)."""
    base = api_base.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


def _resolve_credentials(provider: str) -> Tuple[str, str]:
    """Return (api_key, api_base) for the given provider."""
    if provider == "vllm":
        api_base = (
            os.environ.get("VLLM_API_BASE", "").strip()
            or os.environ.get("LLM_API_BASE", "").strip()
            or DEFAULT_VLLM_API_BASE
        )
        api_key = (
            os.environ.get("VLLM_API_KEY", "").strip()
            or os.environ.get("LLM_API_KEY", "").strip()
            or DEFAULT_VLLM_API_KEY
        )
        return api_key, _normalize_openai_api_base(api_base)

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    api_base = os.environ.get("LLM_API_BASE", "").strip()
    if not (api_key and api_base):
        raise RuntimeError("Set LLM_API_KEY and LLM_API_BASE in .env")
    return api_key, _normalize_openai_api_base(api_base)


@dataclass
class LLMClient:
    """Configured LLM backend; model name comes from CLI args, credentials from .env."""

    provider: str
    model: str
    api_key: str
    api_base: str
    _openai_client: Optional[OpenAI] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.api_base = _normalize_openai_api_base(self.api_base)
        if self.provider in OPENAI_COMPAT_PROVIDERS:
            self._openai_client = OpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
                http_client=_openai_http_client(),
            )

    def complete(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = 1.0,
        max_tokens: Optional[int] = None,
        feature: str = "completion",
        json_mode: bool = False,
    ) -> str:
        kwargs: Dict[str, Any] = {}
        if max_tokens:
            _max_tokens_key = "max_completion_tokens" if self.provider == "openai" else "max_tokens"
            kwargs[_max_tokens_key] = max_tokens
        if temperature:
            kwargs["temperature"] = temperature
        if json_mode and self.provider in JSON_MODE_PROVIDERS:
            kwargs["response_format"] = {"type": "json_object"}

        if self.provider in OPENAI_COMPAT_PROVIDERS:
            started = time.perf_counter()
            resp = self._openai_client.chat.completions.create(
                model=self.model,
                messages=messages,
                **kwargs,
            )
            track_api_response(
                resp,
                provider=self.provider,
                model=self.model,
                call_type="completion",
                feature=feature,
                time_taken=time.perf_counter() - started,
            )
            return (resp.choices[0].message.content or "").strip()

        if self.provider == "litellm":
            try:
                import litellm
            except ImportError as e:
                raise RuntimeError(
                    "llm_provider=litellm requires the litellm package. "
                    "Install with: pip install litellm"
                ) from e
            started = time.perf_counter()
            resp = litellm.completion(
                model=self.model,
                messages=messages,
                api_key=self.api_key,
                api_base=self.api_base,
                **kwargs,
            )
            track_api_response(
                resp,
                provider=self.provider,
                model=self.model,
                call_type="completion",
                feature=feature,
                time_taken=time.perf_counter() - started,
            )
            return (resp.choices[0].message.content or "").strip()

        raise ValueError(
            f"Unknown llm_provider {self.provider!r}; "
            f"expected one of {SUPPORTED_LLM_PROVIDERS}"
        )


def get_llm_client(provider: str, model: str) -> LLMClient:
    model = (model or "").strip()
    provider = (provider or "openai").strip().lower()

    if not model:
        raise RuntimeError("Set --llm_model (model name is configured via CLI, not .env)")
    if provider not in SUPPORTED_LLM_PROVIDERS:
        raise ValueError(
            f"Unknown llm_provider {provider!r}; "
            f"expected one of {SUPPORTED_LLM_PROVIDERS}"
        )

    api_key, api_base = _resolve_credentials(provider)
    return LLMClient(
        provider=provider,
        model=model,
        api_key=api_key,
        api_base=api_base,
    )


def strip_code_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```\w*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def chat(
    llm: LLMClient,
    prompt: str,
    system_prompt: str = "You are a skilled data analyst.",
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    feature: str = "completion",
    json_mode: bool = False,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    return llm.complete(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        feature=feature,
        json_mode=json_mode,
    )


def _json_parse_error(raw: str, *, detail: str = "") -> ValueError:
    suffix = f" ({detail})" if detail else ""
    return ValueError(
        f"Could not parse JSON from LLM response{suffix}: {raw[:200]}..."
    )


def _load_json_from_text(text: str, raw: str) -> Any:
    if not text:
        raise _json_parse_error(raw, detail="empty")
    try:
        result = json_repair.loads(text)
    except (ValueError, TypeError) as exc:
        raise _json_parse_error(raw) from exc
    if result == "":
        raise _json_parse_error(raw)
    return result


def parse_json_from_llm(raw: str) -> Any:
    """Parse JSON from an LLM response, repairing minor formatting issues."""
    return _load_json_from_text(strip_code_fence(raw), raw)


def parse_json_dict_from_llm(raw: str) -> dict:
    """Parse a JSON object from an LLM response; raises ValueError if not a dict."""
    result = parse_json_from_llm(raw)
    if not isinstance(result, dict):
        raise _json_parse_error(raw, detail="expected object")
    return result
