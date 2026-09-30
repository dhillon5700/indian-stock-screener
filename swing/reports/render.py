"""Jinja2 rendering shared by the API and saved reports."""
from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from swing import DISCLAIMER

ENV = Environment(loader=FileSystemLoader(str(Path(__file__).parent / "templates")),
                  autoescape=select_autoescape(["html"]))


def _pct(x, digits=1):
    try:
        return "-" if x is None or x != x else f"{100 * float(x):.{digits}f}%"
    except (TypeError, ValueError):
        return "-"


def _num(x, digits=2):
    try:
        return "-" if x is None or x != x else ("inf" if x == float("inf") else f"{float(x):.{digits}f}")
    except (TypeError, ValueError):
        return "-"


ENV.filters["pct"] = _pct
ENV.filters["num"] = _num


def render(template: str, base: str = "", **ctx) -> str:
    return ENV.get_template(template).render(disclaimer=DISCLAIMER, base=base, **ctx)
