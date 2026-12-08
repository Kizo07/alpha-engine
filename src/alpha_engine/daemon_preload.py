"""Forkserver preload for alpha-engined (see ``daemon_worker.preload``)."""
from .daemon_worker import preload as _preload

try:
    _preload()
except Exception:  # noqa: BLE001 - a broken preload must not kill the forkserver
    pass
