"""
Optional LLM article representation and embeddings (Meridian-style).
Set ENABLE_LLM_REPRESENTATION=1 to run after scrape.
Uses GEMINI_API_KEY or OPENAI_API_KEY; embeddings via EMBEDDING_SERVICE_URL or sentence-transformers.
If using EMBEDDING_SERVICE_URL, the Meridian ML service may require auth; set EMBEDDING_SERVICE_TOKEN
for Bearer token auth.
"""

import json
import os
import re
from functools import lru_cache
from typing import Any

from prompts.article_representation import get_article_representation_prompt


def _is_enabled() -> bool:
    return os.environ.get("ENABLE_LLM_REPRESENTATION", "").strip() in ("1", "true", "yes")


def _call_llm(prompt: str) -> str | None:
    """Call Gemini or OpenAI; return response text or None."""
    text = None
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if api_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model_name = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
            model = genai.GenerativeModel(model_name)
            resp = model.generate_content(prompt, generation_config=genai.types.GenerationConfig(temperature=0))
            if resp and resp.text:
                text = resp.text.strip()
        except Exception:
            pass
    if text:
        return text
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)
            base = os.environ.get("OPENAI_BASE_URL")
            kwargs = {"base_url": base} if base else {}
            r = client.chat.completions.create(
                model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                **kwargs,
            )
            if r.choices and r.choices[0].message.content:
                text = r.choices[0].message.content.strip()
        except Exception:
            pass
    return text


def _parse_representation(raw: str) -> tuple[str, str | None]:
    """Extract JSON from LLM response; return (embedding_text, analysis_payload_json)."""
    embedding_text = raw
    # Try to find a JSON object
    match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            for key in ("Topic", "Subtopic", "Geography", "Scope", "Urgency", "Source", "Entities", "Tags"):
                if key not in obj:
                    obj[key] = [] if key in ("Entities", "Tags") else ""
            return (raw, json.dumps(obj))
        except json.JSONDecodeError:
            pass
    return (raw, None)


@lru_cache(maxsize=1)
def _get_embedding_model():
    """Load SentenceTransformer once per process (cached)."""
    from sentence_transformers import SentenceTransformer
    model_name = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    return SentenceTransformer(model_name)


def _get_embedding(text: str) -> list[float] | None:
    """Compute embedding: external service (EMBEDDING_SERVICE_URL) or in-process sentence-transformers."""
    url = os.environ.get("EMBEDDING_SERVICE_URL", "").strip()
    if url:
        try:
            import httpx
            headers = {}
            token = os.environ.get("EMBEDDING_SERVICE_TOKEN", "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
            r = httpx.post(
                f"{url.rstrip('/')}/embeddings",
                json={"texts": [text]},
                headers=headers or None,
                timeout=60,
            )
            r.raise_for_status()
            data = r.json()
            embs = data.get("embeddings")
            if embs and len(embs) > 0:
                return embs[0]
        except Exception:
            pass
        return None
    try:
        model = _get_embedding_model()
        vec = model.encode(text, normalize_embeddings=True)
        return vec.tolist()
    except Exception:
        return None


def enrich_item(item_id: int, title: str, url: str, body_text: str) -> None:
    """
    If ENABLE_LLM_REPRESENTATION is set: run LLM representation, compute embedding, store in DB.
    Otherwise no-op.
    """
    if not _is_enabled() or not body_text:
        return
    from database import update_item_embedding
    prompt = get_article_representation_prompt(title or "", url or "", body_text)
    raw = _call_llm(prompt)
    if not raw:
        return
    embedding_text, analysis_payload = _parse_representation(raw)
    embedding = _get_embedding(embedding_text)
    embedding_json = json.dumps(embedding) if embedding else None
    update_item_embedding(item_id, embedding_text, analysis_payload, embedding_json)
