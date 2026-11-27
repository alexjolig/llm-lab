"""Confluence-specific building blocks of the RAG pipeline.

- confluence_client.py : fetch pages from the Confluence REST API and convert them to plain text
- chunking.py          : split page text into overlapping chunks with page metadata
- ollama_client.py     : this service's Ollama client (shared implementation)
- vector_store.py      : store page chunks in ChromaDB and search them by similarity

The generic parts (Ollama, ChromaDB, text splitting, chat loop) live in `shared_tools`.
"""
