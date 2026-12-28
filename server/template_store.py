from __future__ import annotations
import os
import json
import time
import requests


class InMemoryStore:
    def __init__(self):
        self._data: dict[str, str] = {}
        self._expiry: dict[str, float] = {}

    def get(self, key: str) -> str | None:
        if key in self._expiry and self._expiry[key] <= time.time():
            self.delete(key)
        return self._data.get(key)

    def set(self, key: str, value: str, ttl: int | None = None) -> None:
        self._data[key] = value
        self._expiry.pop(key, None)
        if ttl:
            self._expiry[key] = time.time() + ttl

    def incr(self, key: str, ttl: int) -> int:
        """Counter that resets ttl seconds after its first increment."""
        current = self.get(key)
        if current is None:
            self.set(key, "1", ttl)
            return 1
        self._data[key] = str(int(current) + 1)
        return int(current) + 1

    def delete(self, key: str) -> bool:
        self._expiry.pop(key, None)
        return self._data.pop(key, None) is not None

    def clear(self) -> None:
        """Removes templates only, never sessions or rate-limit counters."""
        for user in self.list_users():
            self.delete(f"template:{user}")

    def list_users(self) -> list[str]:
        return [k[len("template:"):] for k in self._data if k.startswith("template:")]

    def count(self) -> int:
        return len(self.list_users())


class UpstashRedisStore:
    """Upstash REST API. Commands go in a JSON body, never in the URL."""

    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"}

    def _command(self, *args):
        resp = requests.post(self.url, headers=self.headers, json=list(args), timeout=5)
        resp.raise_for_status()
        return resp.json().get("result")

    def get(self, key: str) -> str | None:
        return self._command("GET", key)

    def set(self, key: str, value: str, ttl: int | None = None) -> None:
        self._command("SET", key, value, *(["EX", ttl] if ttl else []))
        if key.startswith("template:"):
            self._command("SADD", "_enrolled_users", key[len("template:"):])

    def incr(self, key: str, ttl: int) -> int:
        # SET NX creates the counter with its expiry atomically.
        self._command("SET", key, 0, "EX", ttl, "NX")
        return int(self._command("INCR", key))

    def delete(self, key: str) -> bool:
        deleted = self._command("DEL", key)
        if key.startswith("template:"):
            self._command("SREM", "_enrolled_users", key[len("template:"):])
        return bool(deleted)

    def clear(self) -> None:
        for user in self.list_users():
            self.delete(f"template:{user}")

    def list_users(self) -> list[str]:
        return self._command("SMEMBERS", "_enrolled_users") or []

    def count(self) -> int:
        return len(self.list_users())


def get_store():
    """Upstash when KV_REST_API_URL / KV_REST_API_TOKEN are set, else in-memory."""
    url = os.environ.get("KV_REST_API_URL")
    token = os.environ.get("KV_REST_API_TOKEN")
    if url and token:
        return UpstashRedisStore(url, token)
    return InMemoryStore()


def serialize_template(enc_vector_b64: list[str], enc_norm_sq_b64: str, public_key_n: int, password_hash: str | None = None) -> str:
    return json.dumps({
        "enc_vector": enc_vector_b64,
        "enc_norm_sq": enc_norm_sq_b64,
        "public_key_n": public_key_n,
        "password_hash": password_hash,
    })


def deserialize_template(raw: str) -> dict:
    return json.loads(raw)
