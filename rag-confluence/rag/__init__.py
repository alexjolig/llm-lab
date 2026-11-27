"""Building blocks of the Confluence RAG pipeline.

- confluence_client.py : fetch pages from the Confluence REST API and convert them to plain text
- chunking.py          : split page text into overlapping chunks
- ollama_client.py     : talk to the Ollama server (embeddings + chat)
- vector_store.py      : store chunks in ChromaDB and search them by similarity
"""
