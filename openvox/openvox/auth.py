"""API keys and per-key limits on concurrent sessions (sockets + HTTP requests).

Keys are kept only as SHA-256 hashes. Two sources, both optional (no keys at all = auth off):

  OPENVOX_API_KEYS       comma-separated keys, plain or "sha256:<hex>" (plain ones are hashed at start)
  OPENVOX_API_KEYS_FILE  one key per line:  <name> sha256:<hex> [max_streams]   (# comments)
                          make one with:  python scripts/new_api_key.py <name> [max_streams]

A client presents its key like ElevenLabs' API:

  xi-api-key: <key>                 (or "Authorization: Bearer <key>")
  {"xi_api_key": "<key>", ...}      (the first WebSocket message: browsers can't set headers)
  Sec-WebSocket-Protocol: token, <key>    (also accepted on WebSockets)

Each key may have its own limit on concurrent streams (OPENVOX_KEY_MAX_STREAMS is the default
for keys without one; 0 = only the server-wide OPENVOX_MAX_STREAMS applies).
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class ApiKey:
    name: str
    max_streams: int  # 0 = no per-key limit


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _digest(entry: str) -> str:
    entry = entry.strip()
    if entry.startswith("sha256:"):
        h = entry[7:].strip().lower()
        if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("a sha256: key hash must be 64 hex digits")
        return h
    return hash_key(entry)


class KeyStore:
    """Hash -> ApiKey, plus how many streams each key has open right now (thread-safe)."""

    def __init__(self, keys: dict[str, ApiKey]):
        self._keys = keys
        self._open: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    @classmethod
    def from_settings(cls, s) -> "KeyStore":
        default = int(getattr(s, "key_max_streams", 0))
        keys: dict[str, ApiKey] = {}
        for i, entry in enumerate(sorted(getattr(s, "api_keys", ()) or ())):
            keys[_digest(entry)] = ApiKey(f"env-{i + 1}", default)
        path = getattr(s, "api_keys_file", "")
        if path:
            with open(path, encoding="utf-8") as f:
                keys.update(parse_keys_file(f, default))
        return cls(keys)

    def lookup(self, key: Optional[str]) -> Optional[ApiKey]:
        return self._keys.get(hash_key(key)) if key else None

    def acquire(self, k: ApiKey) -> bool:
        """Count one more open stream for this key; False if it is at its limit."""
        with self._lock:
            n = self._open.get(k.name, 0)
            if k.max_streams and n >= k.max_streams:
                return False
            self._open[k.name] = n + 1
            return True

    def release(self, k: ApiKey) -> None:
        with self._lock:
            n = self._open.get(k.name, 0) - 1
            if n > 0:
                self._open[k.name] = n
            else:
                self._open.pop(k.name, None)

    def open_streams(self) -> dict[str, int]:
        with self._lock:
            return dict(self._open)


def parse_keys_file(lines: Iterable[str], default_max: int = 0) -> dict[str, ApiKey]:
    keys: dict[str, ApiKey] = {}
    for n, raw in enumerate(lines, 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) not in (2, 3) or not parts[1].startswith("sha256:"):
            raise ValueError(f"API keys file line {n}: expected '<name> sha256:<hex> [max_streams]'")
        keys[_digest(parts[1])] = ApiKey(parts[0], int(parts[2]) if len(parts) == 3 else default_max)
    return keys


def presented_key(headers, subprotocols: list[str] = ()) -> tuple[Optional[str], Optional[str]]:
    """The key a client sent, and the subprotocol to accept with (when it came that way)."""
    xi = headers.get("xi-api-key", "")
    if xi.strip():  # ElevenLabs' header
        return xi.strip(), None
    auth = headers.get("authorization", "")
    scheme, _, value = auth.partition(" ")
    if scheme.lower() in ("token", "bearer") and value.strip():
        return value.strip(), None
    # Sec-WebSocket-Protocol: token, <key>
    if len(subprotocols) >= 2 and subprotocols[0].lower() == "token":
        return subprotocols[1], subprotocols[0]
    return None, None
