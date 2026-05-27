"""Simple command-line chat interface for the RAG chatbot."""

from __future__ import annotations

import argparse

from rag_bot.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_TOP_K
from rag_bot.document_loader import load_documents
from rag_bot.rag_chain import RAGChatbot
from rag_bot.text_splitter import split_documents


def build_chatbot(file_path: str, chunk_size: int, chunk_overlap: int, top_k: int) -> RAGChatbot:
    """Load the document, split it, and create the chatbot pipeline."""

    documents = load_documents(file_path)
    chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return RAGChatbot(chunks, top_k=top_k)


def main() -> None:
    """Run the interactive terminal chat loop."""

    parser = argparse.ArgumentParser(description="RAG chatbot over a local PDF or text file")
    parser.add_argument("--file", help="Path to a local .pdf, .txt, or .md file")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    file_path = args.file or input("Enter the path to a local PDF or text file: ").strip()
    chatbot = build_chatbot(file_path, args.chunk_size, args.chunk_overlap, args.top_k)

    print("\nRAG chatbot is ready. Type 'exit' to quit.\n")
    chat_history: list[tuple[str, str]] = []

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        answer, documents = chatbot.ask(question, chat_history)
        print(f"\nAssistant: {answer}\n")

        chat_history.append((question, answer))
        if len(chat_history) > 10:
            chat_history = chat_history[-10:]


if __name__ == "__main__":
    main()
