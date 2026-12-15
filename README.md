# rag-playground

Minimal **retrieve → stuff context → answer** loop. No vector DB, no framework — just enough to see the RAG shape clearly.

```text
docs/*.txt  →  chunk + TF overlap rank  →  top context  →  optional LLM answer
```

## Features

- Drop plain `.txt` files into `docs/`
- Rank chunks by term-frequency overlap
- Print top passages for any question
- Optional OpenAI-compatible answer when `OPENAI_API_KEY` is set

## Quick start

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
python rag.py "what is this repo about?"
```

With a key:

```bash
set OPENAI_API_KEY=sk-...   # Windows
python rag.py "summarize the docs" --answer
```

## Layout

| Path | Role |
|------|------|
| `rag.py` | CLI: retrieve (+ optional answer) |
| `docs/` | Source text corpus |
| `requirements.txt` | Optional LLM client deps |

## Notes

Learning / portfolio demo — not a production RAG stack (no embeddings store, no eval harness).

## License

MIT
