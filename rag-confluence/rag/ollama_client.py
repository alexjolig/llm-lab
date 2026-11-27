"""This service's Ollama client (embeddings + chat).

The implementation lives in `shared_tools.ollama_client`; here it is just configured with
this service's settings. One shared instance for the whole program.
"""

from config import settings
from shared_tools.ollama_client import OllamaClient

ollama = OllamaClient(settings)
