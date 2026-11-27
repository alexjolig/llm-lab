"""Building blocks of the RAG pipeline.

- chunking.py      : read PDFs and split their text into overlapping chunks
- ollama_client.py : talk to the Ollama server (embeddings + chat)
- vector_store.py  : store chunks in ChromaDB and search them by similarity
"""
