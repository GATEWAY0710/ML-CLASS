"""
generator.py - asks the local LLM (Ollama) to answer a question.

The generator is the "brain" of a RAG system. It receives:
    - the user's question
    - the retrieved context (the relevant chunks)

It builds a prompt that says: "Here is some context. Answer the question
using ONLY this context." Then it sends the prompt to Ollama, which runs
a local language model (e.g. qwen2.5:3b) and returns an answer.

Why use Ollama?
    Ollama runs LLMs entirely on your machine. No API keys, no cloud, no
    cost. It exposes a simple HTTP API at http://localhost:11434.

We call that HTTP API directly with httpx (no special library needed).
"""

from __future__ import annotations

import httpx

from rag.config import get_settings


class OllamaGenerator:
    """
    Generates answers using a local Ollama model.

    Usage:
        generator = OllamaGenerator()
        answer = generator.generate(question, context_chunks)
    """

    def __init__(self, base_url: str | None = None, model: str | None = None):
        settings = get_settings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_chat_model

    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """Check that Ollama is running. Returns True if it is."""
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False

    # ------------------------------------------------------------------
    def build_prompt(self, question: str, context_chunks: list[str]) -> str:
        """
        Build the full prompt: system instructions + context + question.

        This is where retrieved documents become LLM context. We tell the
        model to answer ONLY from the context, and to say "I don't know"
        when the context does not contain the answer. This reduces
        hallucination (see docs/13_rag_evaluation.md and 19).
        """
        context_block = "\n\n".join(
            f"[Document {i + 1}]\n{chunk}" for i, chunk in enumerate(context_chunks)
        )

        prompt = f"""You are a helpful assistant that answers questions using ONLY the provided context.

Context:
{context_block}

Question: {question}

Instructions:
- Answer using only the context above.
- If the context does not contain the answer, say "I don't know".
- Be concise and clear.

Answer:"""
        return prompt

    # ------------------------------------------------------------------
    def raw_generate(self, prompt: str, temperature: float = 0.2) -> str:
        """
        Send an arbitrary prompt to Ollama and return the raw response.

        Used by query transformation (example 11) where the prompt is not
        a RAG question but a rewriting instruction.
        """
        if not self.is_available():
            raise RuntimeError(
                "Ollama is not running. Please start Ollama first "
                "(open the Ollama app on your machine), then try again."
            )

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        resp = httpx.post(f"{self.base_url}/api/generate", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["response"].strip()

    # ------------------------------------------------------------------
    def chat(self, messages: list[dict], temperature: float = 0.2) -> str:
        """
        Send a chat conversation to Ollama and return the assistant reply.

        `messages` is a list of {"role": "user"|"assistant", "content": ...}.
        Used by conversational RAG (example 12) to keep chat history.
        """
        if not self.is_available():
            raise RuntimeError(
                "Ollama is not running. Please start Ollama first "
                "(open the Ollama app on your machine), then try again."
            )

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        resp = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    # ------------------------------------------------------------------
    def generate(self, question: str, context_chunks: list[str]) -> str:
        """
        Send the prompt to Ollama and return the answer text.
        """
        prompt = self.build_prompt(question, context_chunks)
        return self.raw_generate(prompt)


if __name__ == "__main__":
    generator = OllamaGenerator()
    if not generator.is_available():
        print("Ollama is not running. Start the Ollama app and try again.")
    else:
        context = [
            "Employees receive 25 days of annual leave per year.",
            "The leave policy is described in the employee handbook.",
        ]
        answer = generator.generate("How many vacation days do I get?", context)
        print("Answer:", answer)