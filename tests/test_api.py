import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["ADMIN_PASSWORD"] = "test-admin-password"

from fastapi.testclient import TestClient
from server.app import app, STORE

c = TestClient(app)
N = str((1 << 1023) + 1)


def enroll(user, pin="correct-pin", **extra):
    STORE_body = {"user_id": user, "public_key_n": N, "enc_vector": ["1"] * 512,
                  "enc_norm_sq": "1", "password": pin, **extra}
    return c.post("/api/client/enroll", json=STORE_body).status_code


def reset_rates():
    for key in [k for k in STORE._data if k.startswith("rate:")]:
        STORE.delete(key)


def run_test():
    assert enroll("x/../../flushdb") == 422
    assert enroll("bob", "short") == 422
    assert enroll("bob", enc_vector=["1"]) == 422
    assert enroll("bob", public_key_n="1" * 310 + "2") == 400
    reset_rates()

    os.environ["ENROLL_CODE"] = "invite"
    assert enroll("bob") == 403
    assert enroll("bob", invite_code="invite") == 200
    del os.environ["ENROLL_CODE"]

    for _ in range(5):
        assert enroll("bob", "wrong-pin") == 403
    assert enroll("bob") == 429  # locked, even with the right PIN

    reset_rates()
    assert [enroll(f"u{i}") for i in range(11)][-1] == 429

    assert c.get("/api/users").status_code == 401
    login = c.post("/api/admin/login", json={"username": "admin", "password": "test-admin-password"})
    assert login.status_code == 200 and "httponly" in login.headers["set-cookie"].lower()
    token = c.cookies["admin_session"]
    assert c.get("/api/users").status_code == 200
    assert c.post("/api/db/clear", json={}).status_code == 200
    c.post("/api/admin/logout", json={})
    c.cookies.set("admin_session", token)
    assert c.get("/api/users").status_code == 401  # revoked
    print("PASS: API security tests")


if __name__ == "__main__":
    run_test()
