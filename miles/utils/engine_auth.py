"""The API key miles sends to SGLang engines and to the SGLang router.

Engines started with ``--api-key`` (SGLang 0.5.20) answer 401 to every route but /health and
/metrics without ``Authorization: Bearer <key>``; with an ``--admin-api-key`` the admin routes
(weight updates, pause/continue, flush_cache, memory occupation, ...) need that key instead. An
engine pool that runs one key for both (MSL's ``"single_key": true``) is served by sending the one
key on every request, which is what every miles client here does once a key is configured.

The key is read from a file, never taken from the command line (argv is visible in ``ps`` and is
copied into job logs):

* ``--engine-api-key-file PATH`` (carried to every actor with ``args``), else
* ``$SGLANG_API_KEY_FILE``, else
* the legacy ``--sglang-api-key`` value (miles-launched engines get the same flag).

The file holds the key alone (surrounding whitespace is stripped); an empty or unreadable file is
an error rather than a silent unauthenticated client.
"""

from __future__ import annotations

import functools
import logging
import os
import stat

logger = logging.getLogger(__name__)

KEY_FILE_ENV = "SGLANG_API_KEY_FILE"


def engine_api_key_file(args=None) -> str | None:
    """The configured key file: ``--engine-api-key-file``, else ``$SGLANG_API_KEY_FILE``, else None."""
    path = getattr(args, "engine_api_key_file", None) if args is not None else None
    return path or os.environ.get(KEY_FILE_ENV) or None


def resolve_engine_api_key(args=None) -> str | None:
    """The key to send to engines and the router, or None (unauthenticated engines)."""
    path = engine_api_key_file(args)
    if path:
        return read_api_key_file(path)
    return getattr(args, "sglang_api_key", None) if args is not None else None


@functools.cache
def read_api_key_file(path: str) -> str:
    """Read (once per process) and return the key in ``path``."""
    try:
        with open(path) as f:
            key = f.read().strip()
        mode = os.stat(path).st_mode
    except OSError as error:
        raise ValueError(f"engine API key file {path!r} is not readable: {error.strerror}") from None
    if not key:
        raise ValueError(f"engine API key file {path!r} is empty")
    if mode & (stat.S_IRWXG | stat.S_IRWXO) & (stat.S_IROTH | stat.S_IRGRP):
        logger.warning(f"engine API key file {path!r} is readable by group or others; chmod 600 it")
    return key


def auth_headers(api_key: str | None) -> dict[str, str]:
    """``Authorization: Bearer <key>``, or nothing without a key."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}
