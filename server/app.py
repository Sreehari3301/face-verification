from __future__ import annotations
import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
import numpy as np
from typing import Annotated, Optional

logger = logging.getLogger(__name__)

from fastapi import Cookie, Depends, FastAPI, HTTPException, Path, Request, Response
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from phe import paillier

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from edge.paillier_protocol import PaillierServer
from server.decision_client import get_decider
from server.template_store import get_store, serialize_template, deserialize_template

app = FastAPI(title="Zero-Trust Facial Verification Server")

# Same-origin only unless ALLOWED_ORIGINS names exact origins.
_ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if o.strip() and o.strip() != "*"
]
if _ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

MAX_BODY_BYTES = 3_000_000
EMBEDDING_DIMS = (128, 512)
_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data: blob:; "
    "media-src 'self' blob:; connect-src 'self' data: https://cdn.jsdelivr.net; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)


@app.middleware("http")
async def harden(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "Content-Length required"}, status_code=411)
        if int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "Request too large"}, status_code=413)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = _CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Strict-Transport-Security"] = "max-age=31536000"
    return response


# Pluggable store: in-memory locally, Upstash Redis (Vercel KV) in production.
# See server/template_store.py for why a plain dict breaks on serverless.
STORE = get_store()


# user_id is placed into storage URLs and the admin UI: strict allowlist only.
USER_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


def _check_overwrite(user_id: str, existing_raw: str | None, password: str, invite_code: str, ip: str) -> None:
    """Enrolling needs the invite code; replacing also needs the PIN."""
    required = os.getenv("ENROLL_CODE")
    if not required and os.getenv("VERCEL"):
        raise HTTPException(status_code=503, detail="Enrollment is closed: ENROLL_CODE is not set.")
    # Checked before looking at the name, so strangers cannot probe for users.
    if required and not hmac.compare_digest(invite_code.encode(), required.encode()):
        raise HTTPException(status_code=403, detail="A valid invite code is required to enroll.")
    if not existing_raw:
        return
    # Lock per caller, so one attacker cannot easily lock out the owner.
    keys = {f"pinfail:{user_id}:{ip}": PIN_MAX_FAILURES, f"pinfail:{user_id}": PIN_MAX_FAILURES_ALL_IPS}
    if any(int(STORE.get(k) or 0) >= limit for k, limit in keys.items()):
        raise HTTPException(status_code=429, detail="Too many wrong PINs. Try again later.")
    if not _verify_password(password, deserialize_template(existing_raw).get("password_hash")):
        for k in keys:
            STORE.incr(k, PIN_LOCK_SECONDS)
        raise HTTPException(status_code=403, detail="Incorrect PIN. Cannot overwrite existing template.")


def _client_ip(request: Request) -> str:
    # Vercel overwrites X-Forwarded-For; elsewhere the header can be forged.
    if os.getenv("VERCEL"):
        return request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(name: str, limit: int, window: int = 60):
    def check(request: Request):
        if STORE.incr(f"rate:{name}:{_client_ip(request)}", window) > limit:
            raise HTTPException(status_code=429, detail="Too many requests. Try again later.")
    return Depends(check)


def _server_error(what: str) -> HTTPException:
    logger.exception("%s failed", what)
    return HTTPException(status_code=500, detail=f"{what} failed.")


def _valid_modulus(n: int) -> int:
    if n <= 0 or n % 2 == 0 or n.bit_length() not in (1024, 2048):
        raise HTTPException(status_code=400, detail="Public key must be 1024 or 2048 bits.")
    return n


PIN_MAX_FAILURES = 5
PIN_MAX_FAILURES_ALL_IPS = 50
PIN_LOCK_SECONDS = 15 * 60


def _serialize_encrypted_number(enc_num, public_key) -> str:
    import json
    payload = {
        "n": public_key.n,
        "ciphertext": enc_num.ciphertext(),
        "exponent": enc_num.exponent,
    }
    return base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")


def _deserialize_encrypted_number(s: str) -> "paillier.EncryptedNumber":
    # SECURITY FIX: JSON only. The old pickle.loads() fallback on
    # client-supplied base64 was remote code execution: any caller could
    # send a crafted pickle payload and get it unpickled server-side.
    # All legitimate clients (edge/client.py and the browser dashboard)
    # already send the JSON format, so rejecting anything else breaks
    # nothing legitimate.
    import json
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


# --- User PIN hashing -------------------------------------------------
# SECURITY FIX: user PINs were stored as a single unsalted SHA-256 hex
# digest -- fast to brute-force / rainbow-table. New templates use
# PBKDF2-HMAC-SHA256 with a random 16-byte salt and 200k iterations.
# Format: pbkdf2_sha256$200000$<salt hex>$<hash hex>
# Legacy bare-SHA-256 hashes are still accepted on verify (so existing
# templates keep working) but are never created for new enrolments.
_PBKDF2_ITERATIONS = 200_000


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str | None) -> bool:
    if not stored_hash:
        return False
    try:
        if stored_hash.startswith("pbkdf2_sha256$"):
            _, iterations, salt_hex, hash_hex = stored_hash.split("$")
            digest = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                bytes.fromhex(salt_hex),
                int(iterations),
            )
            return hmac.compare_digest(digest.hex(), hash_hex)
        # Legacy unsalted SHA-256 (64 hex chars) -- accepted for old
        # templates only, never generated any more.
        if len(stored_hash) == 64:
            return hmac.compare_digest(
                hashlib.sha256(password.encode("utf-8")).hexdigest(), stored_hash
            )
    except (ValueError, TypeError):
        return False
    return False



Cipher = Annotated[str, Field(max_length=4000)]
Component = Annotated[float, Field(ge=-1.01, le=1.01, allow_inf_nan=False)]


class EnrollRequest(BaseModel):
    user_id: str = Field(pattern=USER_ID_PATTERN)
    public_key_n: str = Field(pattern=r"^[0-9]{300,620}$")
    enc_vector: list[Cipher] = Field(min_length=128, max_length=512)
    enc_norm_sq: Cipher
    password: str = Field(min_length=8, max_length=128)
    invite_code: str = Field(default="", max_length=128)


class VerifyRequest(BaseModel):
    user_id: str = Field(pattern=USER_ID_PATTERN)
    # An embedding, never an image. The matching server sees it in plaintext.
    query_plain: list[Component] = Field(min_length=128, max_length=512)


@app.get("/", response_class=HTMLResponse)
def read_root():
    dir_path = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(dir_path, "index.html")
    with open(file_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


# Admin auth: no default password. Sessions are random tokens in an HttpOnly
# cookie, stored server-side so logout revokes them.
ADMIN_USER = os.getenv("ADMIN_USER", "admin")
_ADMIN_PASSWORD_FROM_ENV = os.getenv("ADMIN_PASSWORD")
if _ADMIN_PASSWORD_FROM_ENV:
    ADMIN_PASS = _ADMIN_PASSWORD_FROM_ENV
else:
    # Random and never printed / never a known default: admin login is
    # effectively disabled for this process until ADMIN_PASSWORD is set.
    # (Printing the generated value to the log would just move the secret
    # into log storage, so it is deliberately not shown anywhere.)
    ADMIN_PASS = secrets.token_hex(32)
    logger.warning(
        "ADMIN_PASSWORD is not set: admin login is disabled for this "
        "process (a random password was generated internally and is not "
        "shown). Set ADMIN_PASSWORD in the environment to enable it."
    )

ADMIN_SESSION_SECONDS = 3600
ADMIN_COOKIE = "admin_session"


class AdminLoginRequest(BaseModel):
    username: str = Field(max_length=128)
    password: str = Field(max_length=256)


class ChangeAdminCredsRequest(BaseModel):
    new_username: str = Field(max_length=128)
    new_password: str = Field(max_length=256)


def _session_key(token: str) -> str:
    return "session:" + hashlib.sha256(token.encode()).hexdigest()


def _stored_creds() -> dict | None:
    raw = STORE.get("admin:creds")
    return json.loads(raw) if raw else None


def _creds_fingerprint() -> str:
    creds = _stored_creds()
    source = json.dumps(creds) if creds else f"{ADMIN_USER}\0{ADMIN_PASS}"
    return hashlib.sha256(source.encode()).hexdigest()


def verify_admin_auth(admin_session: Optional[str] = Cookie(None)):
    stored = STORE.get(_session_key(admin_session)) if admin_session else None
    if stored != _creds_fingerprint():
        raise HTTPException(status_code=401, detail="Admin authentication required.")


ADMIN_ONLY = [Depends(verify_admin_auth)]


@app.post("/api/admin/login", dependencies=[rate_limit("login", 5, 300)])
def admin_login(req: AdminLoginRequest, request: Request, response: Response):
    creds = _stored_creds()
    username = creds["username"] if creds else ADMIN_USER
    user_ok = hmac.compare_digest(req.username.encode(), username.encode())
    if creds:
        pass_ok = _verify_password(req.password, creds["password_hash"])
    else:
        pass_ok = hmac.compare_digest(req.password.encode(), ADMIN_PASS.encode())
    if not (user_ok and pass_ok):
        raise HTTPException(status_code=401, detail="Invalid admin username or password.")
    token = secrets.token_urlsafe(32)
    STORE.set(_session_key(token), _creds_fingerprint(), ADMIN_SESSION_SECONDS)
    local = request.url.hostname in ("localhost", "127.0.0.1", "testserver")
    response.set_cookie(ADMIN_COOKIE, token, max_age=ADMIN_SESSION_SECONDS,
                        httponly=True, samesite="strict", secure=not local)
    return {"success": True}


@app.get("/api/admin/session", dependencies=ADMIN_ONLY)
def admin_session_status():
    return {"success": True}


@app.post("/api/admin/logout")
def admin_logout(response: Response, admin_session: Optional[str] = Cookie(None)):
    if admin_session:
        STORE.delete(_session_key(admin_session))
    response.delete_cookie(ADMIN_COOKIE)
    return {"success": True}


@app.post("/api/admin/change-credentials", dependencies=ADMIN_ONLY)
def change_admin_credentials(req: ChangeAdminCredsRequest):
    username, password = req.new_username.strip(), req.new_password.strip()
    if not username or len(password) < 12:
        raise HTTPException(status_code=400, detail="Username required; password needs 12+ characters.")
    # Overrides the environment values. Delete the "admin:creds" key to recover.
    STORE.set("admin:creds", json.dumps({"username": username, "password_hash": _hash_password(password)}))
    return {"success": True, "username": username, "message": "Saved. Log in again."}


@app.get("/api/users", dependencies=ADMIN_ONLY)
def get_enrolled_users():
    users = STORE.list_users()
    return {"users": users, "count": len(users)}


@app.delete("/api/client/delete/{user_id}", dependencies=ADMIN_ONLY)
def delete_user(user_id: str = Path(pattern=USER_ID_PATTERN)):
    if not STORE.delete(f"template:{user_id}"):
        raise HTTPException(status_code=404, detail="User not found")
    return {"status": "deleted", "user_id": user_id}


@app.post("/api/db/clear", dependencies=ADMIN_ONLY)
def clear_db():
    STORE.clear()
    return {"status": "cleared"}


VERIFIED_COOKIE = "verified_session"
VERIFIED_SECONDS = 300


@app.get("/api/public-key")
def public_key():
    return {"n": str(get_decider().public_n())}


@app.post("/api/enroll", dependencies=[rate_limit("enroll", 10)])
def enroll(req: EnrollRequest, request: Request):
    """Store a template encrypted under the decision service's public key."""
    if len(req.enc_vector) not in EMBEDDING_DIMS:
        raise HTTPException(status_code=422, detail="Unsupported embedding size.")
    n = get_decider().public_n()
    if req.public_key_n != str(n):
        raise HTTPException(status_code=409, detail="Public key changed. Reload the page.")
    values = req.enc_vector + [req.enc_norm_sq]
    if not all(v.isascii() and v.isdigit() and 0 < int(v) < n * n for v in values):
        raise HTTPException(status_code=422, detail="Invalid ciphertext.")
    key = f"template:{req.user_id}"
    _check_overwrite(req.user_id, STORE.get(key), req.password, req.invite_code, _client_ip(request))
    STORE.set(key, serialize_template(req.enc_vector, req.enc_norm_sq, n, _hash_password(req.password)))
    return {"status": "enrolled", "user_id": req.user_id, "dims": len(req.enc_vector)}


@app.post("/verify", dependencies=[rate_limit("verify", 20)])
def verify(req: VerifyRequest, request: Request, response: Response):
    """Compute the encrypted distance; the decision service decides."""
    if STORE.incr(f"rate:verify-user:{req.user_id}:{_client_ip(request)}", 60) > 10 \
            or STORE.incr(f"rate:verify-user:{req.user_id}", 60) > 60:
        raise HTTPException(status_code=429, detail="Too many attempts for this user.")
    raw = STORE.get(f"template:{req.user_id}")
    if raw is None:
        # Same answer as a failed match: do not reveal who is enrolled.
        response.delete_cookie(VERIFIED_COOKIE)
        return {"match": False}
    template = deserialize_template(raw)
    decider = get_decider()
    n = decider.public_n()
    if int(template["public_key_n"]) != n:
        raise HTTPException(status_code=409, detail="Template uses an old key. Enroll again.")
    dim = len(template["enc_vector"])
    if len(req.query_plain) != dim:
        raise HTTPException(status_code=409, detail="Template uses another face model. Enroll again.")
    try:
        pk = paillier.PaillierPublicKey(n=n)
        enrolled = {
            "enc_vector": [paillier.EncryptedNumber(pk, int(c), 0) for c in template["enc_vector"]],
            "enc_norm_sq": paillier.EncryptedNumber(pk, int(template["enc_norm_sq"]), 0),
        }
        distance = PaillierServer(pk).homomorphic_distance_sq(enrolled, np.array(req.query_plain))
        match = decider.decide(distance.ciphertext(), dim)  # ciphertext() re-randomizes
    except Exception:
        raise _server_error("Verification")
    if match:
        token = secrets.token_urlsafe(32)
        STORE.set("verified:" + hashlib.sha256(token.encode()).hexdigest(), req.user_id, VERIFIED_SECONDS)
        local = request.url.hostname in ("localhost", "127.0.0.1", "testserver")
        response.set_cookie(VERIFIED_COOKIE, token, max_age=VERIFIED_SECONDS,
                            httponly=True, samesite="strict", secure=not local)
    else:
        response.delete_cookie(VERIFIED_COOKIE)
    return {"match": match}


@app.get("/api/me")
def me(verified_session: Optional[str] = Cookie(None)):
    """Protected resources must check this on the server, not in the browser."""
    user = None
    if verified_session:
        user = STORE.get("verified:" + hashlib.sha256(verified_session.encode()).hexdigest())
    if not user or STORE.get(f"template:{user}") is None:
        raise HTTPException(status_code=401, detail="Not verified.")
    return {"user_id": user}


@app.get("/health")
def health():
    return {"status": "ok", "enrolled_users": STORE.count(), "store_type": type(STORE).__name__}
