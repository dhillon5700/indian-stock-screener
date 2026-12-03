"""Optional Telegram / email notifications (``notifications`` in config; off by default).

Credentials come from environment variables named in config, never from the file itself.
Senders are injectable so tests never send anything.
"""
from __future__ import annotations

import logging
import os
import smtplib
from email.message import EmailMessage
from typing import Callable, Optional

from swing import DISCLAIMER
from swing.common.config import Config

log = logging.getLogger("swing.notify")


def _telegram(cfg: Config, text: str, post: Optional[Callable] = None) -> None:
    t = cfg["notifications"]["telegram"]
    token, chat = os.environ.get(t["bot_token_env"]), os.environ.get(t["chat_id_env"])
    if not token or not chat:
        raise RuntimeError(f"telegram enabled but {t['bot_token_env']} / {t['chat_id_env']} are not set")
    if post is None:
        import requests

        post = requests.post
    r = post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat, "text": text[:4000]}, timeout=20)
    if getattr(r, "status_code", 200) != 200:
        raise RuntimeError(f"telegram HTTP {r.status_code}")


def _email(cfg: Config, subject: str, text: str, smtp_factory: Optional[Callable] = None) -> None:
    e = cfg["notifications"]["email"]
    host, user = os.environ.get(e["smtp_host_env"]), os.environ.get(e["user_env"])
    password, to = os.environ.get(e["password_env"]), os.environ.get(e["to_env"])
    if not all([host, user, password, to]):
        raise RuntimeError("email enabled but its SMTP environment variables are not all set")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    msg.set_content(text)
    with (smtp_factory or smtplib.SMTP)(host, int(e["smtp_port"])) as s:
        s.starttls()
        s.login(user, password)
        s.send_message(msg)


def notify(cfg: Config, event: str, subject: str, text: str, post=None, smtp_factory=None) -> list[str]:
    """Send ``text`` for ``event`` (shortlist | failure | drift) on every enabled channel."""
    n = cfg["notifications"]
    if event not in list(n["notify_on"]):
        return []
    text = f"{text}\n\n{DISCLAIMER}"
    sent = []
    for name, fn in (("telegram", lambda: _telegram(cfg, f"{subject}\n{text}", post)),
                     ("email", lambda: _email(cfg, subject, text, smtp_factory))):
        if n[name]["enabled"]:
            try:
                fn()
                sent.append(name)
            except Exception as exc:                     # a notification failure must not break the pipeline
                log.error("%s notification failed: %s", name, exc)
    return sent
