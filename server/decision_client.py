"""Reach the decision service (DECISION_URL), or run it in-process for local demos."""
import logging
import os

import requests


class RemoteDecider:
    def __init__(self, url: str, secret: str):
        self.url, self.headers = url.rstrip("/"), {"X-Decision-Secret": secret}

    def public_n(self) -> int:
        resp = requests.get(f"{self.url}/public-key", headers=self.headers, timeout=10)
        resp.raise_for_status()
        return int(resp.json()["n"])

    def decide(self, ciphertext: int, dim: int) -> bool:
        resp = requests.post(f"{self.url}/decide", headers=self.headers, timeout=10,
                             json={"ciphertext": str(ciphertext), "dim": dim})
        resp.raise_for_status()
        return resp.json()["match"] is True


class LocalDecider:
    def __init__(self):
        from decision.core import Decider
        logging.warning("DECISION_URL not set: this server holds the private key.")
        self._decider = Decider()

    def public_n(self) -> int:
        return self._decider.public_key.n

    def decide(self, ciphertext: int, dim: int) -> bool:
        return self._decider.decide(ciphertext, dim)


_instance = None


def get_decider():
    global _instance
    if _instance is None:
        url = os.getenv("DECISION_URL")
        _instance = RemoteDecider(url, os.environ["DECISION_SECRET"]) if url else LocalDecider()
    return _instance
