"""ASGI entry point for uvicorn: ``uvicorn vyoma.api.factory:app``."""
from vyoma.api.app import create_app

app = create_app()
