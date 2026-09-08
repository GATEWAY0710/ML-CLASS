"""
12_conversational_rag - a chat assistant with memory.

So far every question was answered in isolation. A real assistant must
remember the conversation:

    User:  How many vacation days do I get?
    Bot:   Employees receive 25 days of annual leave per year.
    User:  Can I carry them over?          <- "them" = vacation days
    Bot:   Yes, up to 5 days.

The second question only makes sense with the first one. Two things make
this work:

    1. CHAT HISTORY: we keep the previous messages and send them to the
       model, so it understands "them".

    2. QUERY REPHRASING: before retrieval, we ask the model to rewrite the
       latest question using the history, so the search query is
       self-contained:
           "Can I carry them over?"  ->  "Can unused vacation days be
                                          carried over to the next year?"

The flow for each turn:

    history + new question
              |
              v
    [rephrase]  -> standalone question
              |
              v
    [retrieve]  -> relevant chunks
              |
              v
    [answer]    -> answer (with history + chunks)
              |
              v
    append to history, repeat

Requirements: Ollama must be running (see example 08).
"""

from __future__ import annotations

from pathlib import Path

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


def build_index() -> tuple[TextEmbedder, FAISSVectorStore]:
    docs_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
    chunks: list[StoredDocument] = []
    for path in sorted(docs_dir.glob("*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_recursive(text, chunk_size=300, overlap=50)):
            chunks.append(
                StoredDocument(
                    id=f"{path.name}#{i}",
                    text=chunk,
                    metadata={"source": path.name, "chunk_index": i},
                )
            )
    embedder = TextEmbedder()
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
    return embedder, store


class ConversationalRAG:
    """A chat assistant that remembers the conversation."""

    def __init__(self, embedder: TextEmbedder, store: FAISSVectorStore):
        self.embedder = embedder
        self.store = store
        self.generator = OllamaGenerator()
        self.history: list[dict] = []  # [{"role": ..., "content": ...}, ...]

    # ------------------------------------------------------------------
    def _rephrase(self, question: str) -> str:
        """Rewrite the question so it makes sense without the history."""
        if not self.history:
            return question  # first question needs no rewriting

        history_text = "\n".join(
            f"{m['role']}: {m['content']}" for m in self.history[-6:]
        )
        prompt = f"""Given the conversation history, rewrite the latest user
question so it stands alone and makes sense without the history.
Keep the meaning identical. Output only the rewritten question.

History:
{history_text}

Latest question: {question}

Rewritten question:"""
        return self.generator.raw_generate(prompt)

    # ------------------------------------------------------------------
    def ask(self, question: str) -> str:
        """One full turn: rephrase -> retrieve -> answer -> remember."""

        # 1. Make the question self-contained.
        standalone = self._rephrase(question)
        print(f"    [rephrased to] {standalone}")

        # 2. Retrieve relevant chunks.
        results = self.store.search(
            self.embedder.embed_text(standalone), top_k=3
        )
        context = [r.text for r in results]

        # 3. Build the chat messages: system + history + current turn.
        context_block = "\n\n".join(
            f"[Document {i + 1}]\n{chunk}" for i, chunk in enumerate(context)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer using ONLY the "
                    "provided context. If the context does not contain the "
                    "answer, say \"I don't know\". Be concise.\n\n"
                    f"Context:\n{context_block}"
                ),
            },
            *self.history,
            {"role": "user", "content": question},
        ]

        # 4. Generate the answer.
        answer = self.generator.chat(messages)

        # 5. Remember this turn.
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        return answer


def main():
    generator = OllamaGenerator()
    if not generator.is_available():
        print("Ollama is not running. Please start it and run again.")
        return

    print("Building index...")
    embedder, store = build_index()
    print()

    chat = ConversationalRAG(embedder, store)

    # A short scripted conversation that needs memory.
    turns = [
        "How many vacation days do employees get?",
        "Can I carry them over to next year?",
        "What about sick leave?",
    ]

    for turn in turns:
        print("=" * 60)
        print(f"USER: {turn}")
        print("=" * 60)
        answer = chat.ask(turn)
        print(f"BOT:  {answer}")
        print()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Ask "What about sick leave?" WITHOUT the first two turns. Compare the
#    answer with the one that has history.
# 2. Add a follow-up that refers to something from 5 turns ago. Does the
#    model still remember? (Hint: history is capped at 6 messages.)
# 3. Print the rephrased question for each turn. When does it change?
# 4. Turn this into an interactive loop: while True: input() -> chat.ask()