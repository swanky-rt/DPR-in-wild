"""Thin OpenAI-compatible LLM client wrapper."""

import json
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def get_llm_client():
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    base_url = os.environ.get("LLM_API_BASE", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    if not (api_key and base_url and model):
        raise RuntimeError(
            "Set LLM_API_KEY, LLM_API_BASE, and LLM_MODEL in .env"
        )
    return OpenAI(api_key=api_key, base_url=base_url.rstrip("/")), model


def strip_code_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```\w*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def chat(
    client,
    model: str,
    prompt: str,
    system_prompt: str = "You are a skilled data analyst.",
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
) -> str:
    _kwargs = {}
    if max_tokens:
        _kwargs["max_tokens"] = max_tokens
    if temperature:
        _kwargs["temperature"] = temperature
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        **_kwargs,
    )
    return (resp.choices[0].message.content or "").strip()


def parse_json_from_llm(raw: str) -> Any:
    text = strip_code_fence(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            return json.loads(m.group(0))
        m = re.search(r"\[[\s\S]*\]", text)
        if m:
            return json.loads(m.group(0))
    raise ValueError(f"Could not parse JSON from LLM response: {raw[:200]}...")
