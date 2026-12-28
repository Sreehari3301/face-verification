

from __future__ import annotations
import base64
import secrets
import sys
import os
import numpy as np
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from edge.paillier_protocol import PaillierClient, quantize
from edge.perturbation import CalibratedNoisePerturbation


class EdgeVerificationClient:
    def __init__(self, server_url: str = "http://localhost:8000", epsilon: float = 0.05,
                 key_length: int = 1024, threshold_dist_sq: float = 0.6):
        """
        key_length defaults to 1024 (not 2048) for interactive/dev use --
        2048-bit keys are the production-safe choice but cost ~40-50s per
        embedding encryption on CPU (measured in tests/test_paillier_protocol.py).
        Use 2048 for the final security writeup and latency benchmarks;
        use 1024 while iterating on the rest of the pipeline so you're not
        waiting a minute per verification during development.
        """
        self.server_url = server_url.rstrip("/")
        self.crypto = PaillierClient(key_length=key_length)
        self.perturb = CalibratedNoisePerturbation(epsilon=epsilon)
        self.threshold_dist_sq = threshold_dist_sq

    def _serialize_encrypted_number(self, enc_num) -> str:
        import json
        payload = {
            "n": self.crypto.public_key.n,
            "ciphertext": enc_num.ciphertext(),
            "exponent": enc_num.exponent,
        }
        return base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")

    def _deserialize_encrypted_number(self, s: str):
        # SECURITY FIX: JSON only -- the old pickle.loads() fallback on
        # server-supplied base64 was remote code execution on the edge
        # device. Legitimate servers send the JSON format only.
        import json
        from phe import paillier
        try:
            raw_bytes = base64.b64decode(s, validate=True)
            payload = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(payload, dict) or not all(
                k in payload for k in ("n", "ciphertext", "exponent")
            ):
                raise ValueError("Invalid encrypted-number payload")
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError, AttributeError) as e:
            raise ValueError(f"Invalid encrypted-number payload: {e}") from e
        pub_key = paillier.PaillierPublicKey(n=payload["n"])
        return paillier.EncryptedNumber(pub_key, payload["ciphertext"], payload["exponent"])


    def enroll(self, user_id: str, embedding: np.ndarray, password: str = "", apply_perturbation: bool = True):
        emb = self.perturb.apply(embedding) if apply_perturbation else embedding
        enrolled = self.crypto.encrypt_embedding(emb)

        resp = requests.post(f"{self.server_url}/enroll", json={
            "user_id": user_id,
            "public_key_n": self.crypto.public_key.n,
            "enc_vector": [self._serialize_encrypted_number(c) for c in enrolled["enc_vector"]],
            "enc_norm_sq": self._serialize_encrypted_number(enrolled["enc_norm_sq"]),
            "password": password
        })
        resp.raise_for_status()
        return resp.json()

    def verify(self, user_id: str, embedding: np.ndarray, apply_perturbation: bool = True) -> dict:
        emb = self.perturb.apply(embedding) if apply_perturbation else embedding

        resp = requests.post(f"{self.server_url}/verify", json={
            "user_id": user_id,
            "query_plain": emb.tolist(),
        })
        resp.raise_for_status()
        if resp.json()["public_key_n"] != str(self.crypto.public_key.n):
            raise ValueError("Template was enrolled with a different key")
        enc_distance_sq = self._deserialize_encrypted_number(resp.json()["enc_distance_sq"])

        # Decryption happens ONLY here, on the client, with the private key
        # that never left this process.
        distance_sq = self.crypto.decrypt_distance_sq(enc_distance_sq)
        if not 0 <= distance_sq <= 4.01:
            raise ValueError("Invalid distance")
        is_match = distance_sq <= self.threshold_dist_sq

        return {"distance_sq": distance_sq, "is_match": is_match, "threshold": self.threshold_dist_sq}


if __name__ == "__main__":
    # Manual smoke test against a locally running server.
    np.random.seed(0)
    a = np.random.normal(0, 1, 512)
    a = a / np.linalg.norm(a)
    same = a + np.random.normal(0, 0.02, 512)
    same = same / np.linalg.norm(same)
    diff = np.random.normal(0, 1, 512)
    diff = diff / np.linalg.norm(diff)

    client = EdgeVerificationClient(key_length=1024)
    # Fresh name and PIN each run, so reruns never collide with old templates.
    user, pin = f"demo-{secrets.token_hex(4)}", secrets.token_hex(8)
    print(f"Enrolling user '{user}'...")
    print(client.enroll(user, a, password=pin))

    print("\nVerifying with a SAME-identity probe...")
    print(client.verify(user, same))

    print("\nVerifying with a DIFFERENT-identity probe...")
    print(client.verify(user, diff))
