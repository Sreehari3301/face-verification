"""Holds the Paillier private key. Answers only match / no match."""
from __future__ import annotations

import logging
import os

from phe import paillier

SCALE_SQ = 10 ** 12
# Squared-distance thresholds: 128-d face-api.js (browser), 512-d FaceNet (CLI).
THRESHOLDS = {128: 0.36, 512: 0.6}


class Decider:
    def __init__(self):
        p, q = os.getenv("DECISION_KEY_P"), os.getenv("DECISION_KEY_Q")
        if p and q:
            self.public_key = paillier.PaillierPublicKey(int(p) * int(q))
            self.private_key = paillier.PaillierPrivateKey(self.public_key, int(p), int(q))
        elif os.getenv("VERCEL"):
            raise RuntimeError("Set DECISION_KEY_P and DECISION_KEY_Q (python -m decision.keygen)")
        else:
            logging.warning("Temporary key: enrollments are lost when this process restarts.")
            self.public_key, self.private_key = paillier.generate_paillier_keypair(n_length=2048)

    def decide(self, ciphertext: int, dim: int) -> bool:
        value = self.private_key.decrypt(paillier.EncryptedNumber(self.public_key, ciphertext, 0))
        distance_sq = value / SCALE_SQ
        return 0 <= distance_sq <= THRESHOLDS[dim]
