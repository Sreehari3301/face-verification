

from __future__ import annotations
import secrets
import sys
import os
import numpy as np
import requests
from phe import paillier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from edge.paillier_protocol import quantize
from edge.perturbation import CalibratedNoisePerturbation


class EdgeVerificationClient:
    """Encrypts with the public key only; the server side decides."""

    def __init__(self, server_url: str | None = None, epsilon: float = 0.05):
        self.server_url = (server_url or os.getenv("SERVER_URL", "http://localhost:8000")).rstrip("/")
        self.perturb = CalibratedNoisePerturbation(epsilon=epsilon)

    def enroll(self, user_id: str, embedding: np.ndarray, password: str, apply_perturbation: bool = True):
        resp = requests.get(f"{self.server_url}/api/public-key")
        resp.raise_for_status()
        n = int(resp.json()["n"])
        public_key = paillier.PaillierPublicKey(n=n)
        q = quantize(self.perturb.apply(embedding) if apply_perturbation else embedding)
        resp = requests.post(f"{self.server_url}/api/enroll", json={
            "user_id": user_id,
            "public_key_n": str(n),
            "enc_vector": [str(public_key.encrypt(int(x)).ciphertext()) for x in q],
            "enc_norm_sq": str(public_key.encrypt(int(np.sum(q ** 2))).ciphertext()),
            "password": password,
        })
        resp.raise_for_status()
        return resp.json()

    def verify(self, user_id: str, embedding: np.ndarray, apply_perturbation: bool = True) -> dict:
        emb = self.perturb.apply(embedding) if apply_perturbation else embedding
        resp = requests.post(f"{self.server_url}/verify",
                             json={"user_id": user_id, "query_plain": emb.tolist()})
        resp.raise_for_status()
        return resp.json()


if __name__ == "__main__":
    # Manual smoke test against a locally running server.
    np.random.seed(0)
    a = np.random.normal(0, 1, 512)
    a = a / np.linalg.norm(a)
    same = a + np.random.normal(0, 0.02, 512)
    same = same / np.linalg.norm(same)
    diff = np.random.normal(0, 1, 512)
    diff = diff / np.linalg.norm(diff)

    client = EdgeVerificationClient()
    # Fresh name and PIN each run, so reruns never collide with old templates.
    user, pin = f"demo-{secrets.token_hex(4)}", secrets.token_hex(8)
    print(f"Enrolling user '{user}'...")
    print(client.enroll(user, a, password=pin))

    print("\nVerifying with a SAME-identity probe...")
    print(client.verify(user, same))

    print("\nVerifying with a DIFFERENT-identity probe...")
    print(client.verify(user, diff))
