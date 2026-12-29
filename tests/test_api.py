"""API security tests. Run: python tests/test_api.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["ADMIN_PASSWORD"] = "test-admin-password"

from fastapi.testclient import TestClient
from server.app import app, STORE

c = TestClient(app)
N = c.get("/api/public-key").json()["n"]


def enroll(user, pin="correct-pin", **extra):
    STORE_body = {"user_id": user, "public_key_n": N, "enc_vector": ["1"] * 128,
                  "enc_norm_sq": "1", "password": pin, **extra}
    return c.post("/api/enroll", json=STORE_body).status_code


def reset_rates():
    for key in [k for k in STORE._data if k.startswith("rate:")]:
        STORE.delete(key)


def check_decision():
    """The server decides: same vector matches, a different one does not."""
    from phe import paillier
    pk = paillier.PaillierPublicKey(int(N))
    q = [1_000_000] + [0] * 127
    body = {"user_id": "face", "public_key_n": N, "password": "correct-pin",
            "enc_vector": [str(pk.encrypt(x).ciphertext()) for x in q],
            "enc_norm_sq": str(pk.encrypt(10 ** 12).ciphertext())}
    assert c.post("/api/enroll", json=body).status_code == 200
    other = [0.0, 1.0] + [0.0] * 126
    assert c.post("/verify", json={"user_id": "face", "query_plain": other}).json() == {"match": False}
    assert c.get("/api/me").status_code == 401
    same = [1.0] + [0.0] * 127
    assert c.post("/verify", json={"user_id": "face", "query_plain": same}).json() == {"match": True}
    assert c.get("/api/me").json() == {"user_id": "face"}
    reset_rates()


def run_test():
    check_decision()
    assert enroll("x/../../flushdb") == 422
    assert enroll("bob", "short") == 422
    assert enroll("bob", enc_vector=["1"]) == 422
    assert enroll("bob", public_key_n="1" * 310) == 409
    reset_rates()

    os.environ["ENROLL_CODE"] = "invite"
    assert enroll("bob") == 403
    assert enroll("bob", invite_code="invite") == 200
    del os.environ["ENROLL_CODE"]

    for _ in range(5):
        assert enroll("bob", "wrong-pin") == 403
    assert enroll("bob") == 429  # this caller is locked
    assert c.get("/api/client/exists/bob").status_code == 404
    assert c.post("/verify", json={"user_id": "nobody", "query_plain": [0.0] * 128}).json() == {"match": False}

    reset_rates()
    assert [enroll(f"u{i}") for i in range(11)][-1] == 429

    assert c.get("/api/users").status_code == 401
    login = c.post("/api/admin/login", json={"username": "admin", "password": "test-admin-password"})
    assert login.status_code == 200 and "httponly" in login.headers["set-cookie"].lower()
    token = c.cookies["admin_session"]
    assert c.get("/api/users").status_code == 200
    assert c.post("/api/db/clear", json={}).status_code == 200
    new = {"new_username": "boss", "new_password": "a-much-longer-password"}
    assert c.post("/api/admin/change-credentials", json=new).status_code == 200
    assert c.get("/api/users").status_code == 401  # old session ends
    assert c.post("/api/admin/login", json={"username": "boss", "password": new["new_password"]}).status_code == 200
    token = c.cookies["admin_session"]
    c.post("/api/admin/logout", json={})
    c.cookies.set("admin_session", token)
    assert c.get("/api/users").status_code == 401  # revoked
    print("PASS: API security tests")


if __name__ == "__main__":
    run_test()
