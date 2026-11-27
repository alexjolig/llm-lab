"""PDF-specific building blocks of the RAG pipeline.

- chunking.py      : read PDFs and split their text into overlapping chunks
- ollama_client.py : this service's Ollama client (shared implementation)
- vector_store.py  : store PDF chunks in ChromaDB and search them by similarity

The generic parts (Ollama, ChromaDB, text splitting, chat loop) live in `shared_tools`.
"""
