"""
Ciphertext template storage.

Why this exists: Vercel (and serverless generally) does not guarantee your
process stays alive or that the next request hits the same instance. A
plain Python dict, like the one in the original server/app.py, will
silently lose every enrolled template on the next cold start or when a
request lands on a different instance. This is a correctness bug, not a
performance one -- enroll() would appear to succeed and then verify()
would 404 unpredictably.

This module stores the SAME kind of data either way: only ciphertext
blobs and public key material. Swapping the backend does not change what
the server can see -- it never sees plaintext or private key material in
either mode.

Local dev:  in-memory dict (fine, single process, you control the lifetime)
Vercel:     Upstash Redis via REST API (what Vercel KV is backed by).
            Set KV_REST_API_URL and KV_REST_API_TOKEN as environment
            variables (Vercel sets these automatically once you attach a
            KV store to your project -- see deployment steps in README).
"""

from __future__ import annotations
import os
import json
import requests


class InMemoryStore:
    def __init__(self):
        self._data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def set(self, key: str, value: str) -> None:
        self._data[key] = value

    def delete(self, key: str) -> bool:
        if key in self._data:
            del self._data[key]
            return True
        return False

    def clear(self) -> None:
        self._data.clear()

    def list_users(self) -> list[str]:
        return [k.replace("template:", "") for k in self._data.keys() if k.startswith("template:")]

    def count(self) -> int:
        return len(self.list_users())


class UpstashRedisStore:
    """Talks to Upstash's REST API directly -- no redis TCP client needed,
    which matters because serverless functions can't hold a persistent TCP
    connection open between invocations anyway."""

    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"}

    def get(self, key: str) -> str | None:
        resp = requests.get(f"{self.url}/get/{key}", headers=self.headers, timeout=5)
        resp.raise_for_status()
        result = resp.json().get("result")
        return result

    def set(self, key: str, value: str) -> None:
        resp = requests.post(f"{self.url}/set/{key}", headers=self.headers,
                              data=value.encode("utf-8"), timeout=5)
        resp.raise_for_status()
        # Keep track of user_id in _enrolled_users set
        if key.startswith("template:"):
            user_id = key.replace("template:", "")
            try:
                requests.get(f"{self.url}/sadd/_enrolled_users/{user_id}", headers=self.headers, timeout=3)
            except Exception:
                pass

    def delete(self, key: str) -> bool:
        resp = requests.post(f"{self.url}/del/{key}", headers=self.headers, timeout=5)
        if key.startswith("template:"):
            user_id = key.replace("template:", "")
            try:
                requests.get(f"{self.url}/srem/_enrolled_users/{user_id}", headers=self.headers, timeout=3)
            except Exception:
                pass
        return resp.status_code == 200

    def clear(self) -> None:
        resp = requests.post(f"{self.url}/flushdb", headers=self.headers, timeout=5)
        resp.raise_for_status()

    def list_users(self) -> list[str]:
        try:
            resp = requests.get(f"{self.url}/smembers/_enrolled_users", headers=self.headers, timeout=5)
            if resp.status_code == 200:
                res = resp.json().get("result")
                if isinstance(res, list):
                    return res
        except Exception:
            pass
        return []

    def count(self) -> int:
        users = self.list_users()
        return len(users)

    def increment_count(self) -> None:
        pass


def get_store():
    """
    Picks the backend based on environment. On Vercel with a KV store
    attached, KV_REST_API_URL / KV_REST_API_TOKEN are set automatically.
    Locally, falls back to in-memory (matches the behavior you already
    tested with uvicorn).
    """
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
