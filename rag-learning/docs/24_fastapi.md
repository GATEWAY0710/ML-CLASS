# Lesson 24 — FastAPI: Serving RAG

> **What you will learn:** how to expose the RAG system as a web API with
> FastAPI, and how to test it.

---

## 1. Why a web API

So far everything runs in a script. A real application needs a **web API**:
other programs (a chat UI, a mobile app, another service) send questions
over HTTP and receive answers.

```
Chat UI  --POST /ask-->  FastAPI  --retrieve-->  FAISS
   ^                        |                        |
   |                        +--generate-->  Ollama  |
   +------------------ JSON answer <----------------+
```

---

## 2. The FastAPI app

`api/main.py` defines:

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Is the API up? Is Ollama up? |
| `/ask` | POST | Full RAG: question in, answer + sources out |

### Request

```json
{"question": "How many vacation days do I get?", "top_k": 3}
```

### Response

```json
{
  "question": "How many vacation days do I get?",
  "answer": "Employees receive 25 days of annual leave per year.",
  "sources": [
    {"text": "Employees receive 25 days...", "source": "employee_handbook.md", "score": 0.577}
  ]
}
```

---

## 3. Pydantic models

FastAPI uses Pydantic to validate requests and responses:

```python
class AskRequest(BaseModel):
    question: str
    top_k: int = 3

class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
```

If the client sends a bad request (e.g. empty question), FastAPI returns a
400 automatically — or we raise one ourselves:

```python
if not request.question.strip():
    raise HTTPException(status_code=400, detail="question must not be empty")
```

---

## 4. Run it

```bash
python api/main.py
```

Then open http://localhost:8000/docs — FastAPI gives you an interactive
API browser where you can click "Try it out".

---

## 5. Test it

```python
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)
r = client.post("/ask", json={"question": "How many vacation days do I get?"})
print(r.json()["answer"])
```

---

## Exercises

### Beginner
1. Add a `GET /` endpoint that returns a welcome message.

### Intermediate
2. Add a `POST /retrieve` endpoint that returns only the sources (no
   generation). Useful for debugging retrieval.

### Challenge
3. Add rate limiting (e.g. `slowapi`) to `/ask`.
4. Add per-user filtering: accept a `user_id` in the request and filter
   the vector store by it (see Lesson 20).