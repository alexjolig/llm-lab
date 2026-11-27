"""Building blocks shared by the RAG services in this repo.

- settings.py      : BaseRagSettings, the configuration fields every service has in common
- chunking.py      : split text into overlapping chunks
- ollama_client.py : OllamaClient, talks to the Ollama server (embeddings + chat)
- vector_store.py  : VectorStore, stores chunks in ChromaDB and searches them by similarity
- chat.py          : run_chat, the interactive retrieve -> augment -> generate loop

Nothing here knows about a specific document source (PDF, Confluence, ...): each service
passes in its own settings instance and its own source-specific formatting.
"""
