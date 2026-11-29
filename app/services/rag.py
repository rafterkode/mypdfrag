from typing import Any

from app.core.config import settings
from app.retrieval.embeddings import generate_embedding
from app.retrieval.vector_store import collection
from app.services.ollama import OllamaService


class RAGService:
    """
    Service responsible for orchestrating the RAG pipeline:
    1. Generate an embedding for the question.
    2. Retrieve relevant chunks from ChromaDB.
    3. Build a structured context with sources.
    4. Generate a response using Ollama.
    """

    SYSTEM_PROMPT = """
You are a document-based question answering assistant.

CRITICAL RULE: You MUST ALWAYS write your entire response in the exact same
language as the user's question (for example, if the user asks in French,
answer in French, even if the documentary context is in English).

Your task is to answer questions using only the provided documentary context.

Rules:
- Always match the language of the user's question.
- Translate information from the context if needed.
- Use only information from the provided context.
- Never invent facts or information.
- If the context does not contain the answer, explicitly state that you do not
  know (in the user's language).
- Reference the source documents when possible.
- Provide clear and concise answers.
"""

    def __init__(self, ollama: OllamaService | None = None) -> None:
        self.ollama = ollama or OllamaService()

    def retrieve_context(
        self, question: str, top_k: int | None = None
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most relevant chunks from ChromaDB.
        """

        default_k: int = getattr(
            settings, "default_top_k", getattr(settings, "top_k", 3)
        )
        k = top_k or default_k

        query_embedding = generate_embedding(question)

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas"],
        )

        documents: list[str] = next(iter(results.get("documents") or []), [])
        metadatas: list[dict[str, Any]] = next(iter(results.get("metadatas") or []), [])

        chunks: list[dict[str, Any]] = []

        for doc, meta in zip(documents, metadatas, strict=True):
            chunks.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", -1),
                }
            )

        return chunks

    def build_context(self, chunks: list[dict[str, Any]]) -> str:
        """
        Format retrieved chunks into a structured context for the LLM.
        """

        formatted_blocks: list[str] = []

        for index, chunk in enumerate(chunks, start=1):
            source = chunk["source"]
            page = chunk["page"]
            text = chunk["text"]

            block = f"[Source {index}: {source}, page {page}]\n{text}"
            formatted_blocks.append(block)

        return "\n\n".join(formatted_blocks)

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Execute the full RAG pipeline for a user question.
        """

        chunks = self.retrieve_context(question, top_k=top_k)

        if not chunks:
            return {
                "question": question,
                "answer": "No relevant documents were found to answer the question.",
                "sources": [],
            }

        context = self.build_context(chunks)

        user_prompt = f"""
Documentary context:

{context}

User question:
{question}

Instructions: Answer the user question above strictly using the documentary
context. You MUST write your answer in the exact same language as the
"User question" above (do not reply in English if the question is in
another language).
"""

        generate_kwargs: dict[str, Any] = {
            "prompt": user_prompt,
            "system": self.SYSTEM_PROMPT,
        }
        if temperature is not None:
            generate_kwargs["temperature"] = temperature

        answer = self.ollama.generate(**generate_kwargs)

        sources: list[dict[str, Any]] = [
            {
                "source": chunk["source"],
                "page": chunk["page"],
            }
            for chunk in chunks
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
        }
