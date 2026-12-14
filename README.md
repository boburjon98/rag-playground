# rag-playground

Tiny retrieval example. No vector DB, no API keys.

1. Drop a few `.txt` files into `docs/`
2. Run `python rag.py "your question"`
3. It ranks chunks by simple TF overlap and prints the top ones

Not a real production RAG stack — just enough to see the retrieve → stuff context → answer shape.

## Setup

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
pip install -r requirements.txt
python rag.py "what is this repo about?"
```

`answer` mode needs `OPENAI_API_KEY` if you want a model reply. Without it, only retrieved chunks are shown.
