"""ASGI entry point: ``uvicorn project_c.api.main:app``."""

from project_c.api.app import create_app

app = create_app()
