"""Minimal RAG-shaped demo: retrieve by token overlap, optional LLM answer."""

from __future__ import annotations

import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

DOCS = Path(__file__).parent / "docs"
CHUNK = 420
OVERLAP = 80


def tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9']+", text.lower()) if len(t) > 2}


def chunk_text(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    out = []
    i = 0
    while i < len(text):
        out.append(text[i : i + CHUNK])
        i += max(CHUNK - OVERLAP, 1)
    return out


def load_chunks() -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    for path in sorted(DOCS.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        for part in chunk_text(raw):
            chunks.append((path.name, part))
    return chunks


def retrieve(query: str, k: int = 3) -> list[tuple[str, str, float]]:
    q = tokenize(query)
    scored = []
    for name, text in load_chunks():
        toks = tokenize(text)
        if not toks:
            continue
        score = len(q & toks) / (len(q) ** 0.5)
        scored.append((name, text, score))
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:k]


def maybe_answer(query: str, contexts: list[tuple[str, str, float]]) -> str | None:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    context = "\n\n".join(f"[{n}] {t}" for n, t, _ in contexts)
    payload = (
        '{"model":"gpt-4o-mini","messages":['
        '{"role":"system","content":"Answer using only the provided context. If missing, say you do not know."},'
        f'{{"role":"user","content":{repr("Context:\\n" + context + "\\n\\nQuestion: " + query)}}}'
        "]}"
    ).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read().decode()
    except urllib.error.URLError as exc:
        return f"(request failed: {exc})"
    m = re.search(r'"content"\s*:\s*"(.*?)"\s*(?:,|})', data, re.S)
    if not m:
        return data[:400]
    return bytes(m.group(1), "utf-8").decode("unicode_escape")


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "what is rag?"
    hits = retrieve(query)
    print(f"query: {query}\n")
    for i, (name, text, score) in enumerate(hits, 1):
        print(f"{i}. {name}  score={score:.3f}")
        print(text)
        print()
    answer = maybe_answer(query, hits)
    if answer:
        print("--- answer ---")
        print(answer)
    else:
        print("(no OPENAI_API_KEY — showing retrieval only)")


if __name__ == "__main__":
    main()
