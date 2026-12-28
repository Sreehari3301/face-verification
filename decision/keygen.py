"""Print a new key pair for the decision service: python -m decision.keygen"""
from phe import paillier

_, key = paillier.generate_paillier_keypair(n_length=2048)
print(f"DECISION_KEY_P={key.p}\nDECISION_KEY_Q={key.q}")
