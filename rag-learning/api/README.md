# API — Serving RAG over HTTP

This folder turns the RAG system into a web API with FastAPI.

## Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Is the API up? Is Ollama up? |
| `/ask` | POST | Full RAG: question in, answer + sources out |

## Run it

```bash
python api/main.py
```

Then open http://localhost:8000/docs for the interactive API browser.

## Try it

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many vacation days do I get?"}'
```

## Test it

```bash
python -c "
from fastapi.testclient import TestClient
from api.main import app
client = TestClient(app)
print(client.get('/health').json())
print(client.post('/ask', json={'question': 'How many vacation days do I get?'}).json())
"
```

## Requirements

- Ollama must be running (start the Ollama app).
- The chat model from `.env` must be pulled.

See `docs/24_fastapi.md` for the full lesson.