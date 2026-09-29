"""One server for the Stock Screener UI and the ``/swing`` API.

Uses Streamlit's ASGI ``App`` (experimental in Streamlit 1.58+) to mount the
FastAPI sub-app at ``/swing`` next to the unchanged ``ui/app.py``.

Run:  ``python -m swing.main serve``  (or ``uvicorn swing.server:app --port 8501``)

If a future Streamlit release drops ``App``, run the API standalone instead:
``uvicorn swing.api:app --port 8502`` and keep ``streamlit run ui/app.py``.
"""
from __future__ import annotations

from starlette.routing import Mount

from swing.api import create_api
from swing.common.config import REPO_ROOT


def create_app():
    try:
        from streamlit.web.server.starlette import App
    except ImportError as exc:  # pragma: no cover - depends on Streamlit version
        raise RuntimeError(
            "This Streamlit version has no ASGI App; run the API standalone: uvicorn swing.api:app --port 8502"
        ) from exc
    return App(str(REPO_ROOT / "ui" / "app.py"), routes=[Mount("/swing", app=create_api())])


def __getattr__(name: str):
    if name == "app":
        return create_app()
    raise AttributeError(name)
