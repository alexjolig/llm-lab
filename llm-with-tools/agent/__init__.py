"""LangGraph agent with tools.

- knowledge.py : read-only search over the rag-pdf / rag-confluence ChromaDB indexes
- tools.py     : the tools (search PDFs, search Confluence, current date/time, add numbers)
- graph.py     : the LangGraph agent (model <-> tools loop) and its wiring from settings
"""
