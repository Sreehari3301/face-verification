from __future__ import annotations
import base64
import hashlib
import hmac
import logging
import secrets
import time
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
EMBEDDING_DIM = 512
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


def _check_overwrite(user_id: str, existing_raw: str | None, password: str, invite_code: str) -> None:
    """New names need the invite code (if set). Replacing needs the PIN."""
    if not existing_raw:
        required = os.getenv("ENROLL_CODE")
        if required and not hmac.compare_digest(invite_code.encode(), required.encode()):
            raise HTTPException(status_code=403, detail="A valid invite code is required to enroll.")
        return
    fail_key = f"pinfail:{user_id}"
    if int(STORE.get(fail_key) or 0) >= PIN_MAX_FAILURES:
        raise HTTPException(status_code=429, detail="Too many wrong PINs. Try again later.")
    if not _verify_password(password, deserialize_template(existing_raw).get("password_hash")):
        STORE.incr(fail_key, PIN_LOCK_SECONDS)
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
    public_key_n: int
    enc_vector: list[Cipher] = Field(min_length=EMBEDDING_DIM, max_length=EMBEDDING_DIM)
    enc_norm_sq: Cipher
    password: str = Field(min_length=8, max_length=128)
    invite_code: str = Field(default="", max_length=128)


class VerifyRequest(BaseModel):
    user_id: str = Field(pattern=USER_ID_PATTERN)
    # Quantized server-side. The server sees this in plaintext.
    query_plain: list[Component] = Field(min_length=EMBEDDING_DIM, max_length=EMBEDDING_DIM)


EMBEDDER = None

def get_embedder():
    global EMBEDDER
    if EMBEDDER is None:
        from edge.embedding import FaceEmbedder
        EMBEDDER = FaceEmbedder()
    return EMBEDDER


class EmbedBase64Request(BaseModel):
    image_base64: str = Field(max_length=2_800_000)


class ClientEnrollRequest(EnrollRequest):
    public_key_n: str = Field(pattern=r"^[0-9]{300,620}$")


class UnpackRequest(BaseModel):
    enc_distance_sq: Cipher


@app.get("/", response_class=HTMLResponse)
def read_root():
    dir_path = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(dir_path, "index.html")
    with open(file_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


@app.post("/api/embed", dependencies=[rate_limit("embed", 10)])
def extract_embedding_base64(req: EmbedBase64Request):
    try:
        import base64
        from PIL import Image
        import io
        
        data = req.image_base64
        if "," in data:
            data = data.split(",")[1]
        img_bytes = base64.b64decode(data)
        opened = Image.open(io.BytesIO(img_bytes))
        if opened.width * opened.height > 4_000_000:
            raise ValueError("Image too large")
        image = opened.convert("RGB")
        
        embedder = get_embedder()
        emb = embedder.embed(image)
        return {"embedding": emb.tolist()}
    except ModuleNotFoundError as e:
        raise HTTPException(
            status_code=501,
            detail="Face recognition is not available on this server."
        )
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image or no face detected.")
    except Exception:
        raise _server_error("Embedding extraction")


@app.post("/api/client/enroll", dependencies=[rate_limit("enroll", 10)])
def client_enroll(req: ClientEnrollRequest):
    try:
        user_key = f"template:{req.user_id}"
        existing_raw = STORE.get(user_key)

        _check_overwrite(req.user_id, existing_raw, req.password, req.invite_code)
        pw_hash = _hash_password(req.password)

        pub_n = _valid_modulus(int(req.public_key_n))
        public_key = paillier.PaillierPublicKey(n=pub_n)
        
        enc_vector_b64 = []
        for c_str in req.enc_vector:
            enc_num = paillier.EncryptedNumber(public_key, int(c_str), 0)
            enc_vector_b64.append(_serialize_encrypted_number(enc_num, public_key))
            
        enc_norm_sq_num = paillier.EncryptedNumber(public_key, int(req.enc_norm_sq), 0)
        enc_norm_sq_b64 = _serialize_encrypted_number(enc_norm_sq_num, public_key)
        
        template_json = serialize_template(enc_vector_b64, enc_norm_sq_b64, pub_n, pw_hash)
        STORE.set(user_key, template_json)
            
        return {"status": "enrolled", "user_id": req.user_id, "dims": len(req.enc_vector)}
    except HTTPException as e:
        raise e
    except Exception:
        raise _server_error("Enrollment")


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


def _creds_fingerprint() -> str:
    return hashlib.sha256(f"{ADMIN_USER}\0{ADMIN_PASS}".encode()).hexdigest()


def verify_admin_auth(admin_session: Optional[str] = Cookie(None)):
    stored = STORE.get(_session_key(admin_session)) if admin_session else None
    if stored != _creds_fingerprint():
        raise HTTPException(status_code=401, detail="Admin authentication required.")


ADMIN_ONLY = [Depends(verify_admin_auth)]


@app.post("/api/admin/login", dependencies=[rate_limit("login", 5, 300)])
def admin_login(req: AdminLoginRequest, request: Request, response: Response):
    user_ok = hmac.compare_digest(req.username.encode(), ADMIN_USER.encode())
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
    global ADMIN_USER, ADMIN_PASS
    if not req.new_username.strip() or len(req.new_password.strip()) < 12:
        raise HTTPException(status_code=400, detail="Username required; password needs 12+ characters.")
    ADMIN_USER = req.new_username.strip()
    ADMIN_PASS = req.new_password.strip()
    # In memory only: set ADMIN_PASSWORD in the environment for a durable change.
    return {"success": True, "username": ADMIN_USER,
            "message": "Updated in memory only. Log in again."}


@app.get("/api/users", dependencies=ADMIN_ONLY)
def get_enrolled_users():
    users = STORE.list_users()
    return {"users": users, "count": len(users)}


@app.get("/api/client/exists/{user_id}", dependencies=[rate_limit("exists", 30)])
def user_exists(user_id: str = Path(pattern=USER_ID_PATTERN)):
    return {"exists": STORE.get(f"template:{user_id}") is not None}


@app.delete("/api/client/delete/{user_id}", dependencies=ADMIN_ONLY)
def delete_user(user_id: str = Path(pattern=USER_ID_PATTERN)):
    if not STORE.delete(f"template:{user_id}"):
        raise HTTPException(status_code=404, detail="User not found")
    return {"status": "deleted", "user_id": user_id}


@app.post("/api/db/clear", dependencies=ADMIN_ONLY)
def clear_db():
    STORE.clear()
    return {"status": "cleared"}


@app.post("/api/client/unpack_distance", dependencies=[rate_limit("unpack", 30)])
def unpack_distance(req: UnpackRequest):
    try:
        enc_num = _deserialize_encrypted_number(req.enc_distance_sq)
        return {"ciphertext": str(enc_num.ciphertext())}
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid ciphertext payload.")
    except Exception:
        raise _server_error("Unpacking distance")



@app.post("/enroll", dependencies=[rate_limit("enroll", 10)])
def enroll(req: EnrollRequest):
    """Stores a ciphertext template. Server never sees a raw embedding here."""
    try:
        user_key = f"template:{req.user_id}"
        existing_raw = STORE.get(user_key)

        _check_overwrite(req.user_id, existing_raw, req.password, req.invite_code)
        _valid_modulus(req.public_key_n)
        pw_hash = _hash_password(req.password)

        template_json = serialize_template(req.enc_vector, req.enc_norm_sq, req.public_key_n, pw_hash)
        STORE.set(user_key, template_json)

        return {"status": "enrolled", "user_id": req.user_id, "dims": len(req.enc_vector)}
    except HTTPException as e:
        raise e
    except Exception:
        raise _server_error("Enrollment")



@app.post("/verify", dependencies=[rate_limit("verify", 20)])
def verify(req: VerifyRequest):
    """
    Computes Enc(||enrolled - query||^2) and returns it to the client.
    The server never decrypts this value and never learns the match/no-match
    outcome -- that decision happens client-side after decryption.
    """
    try:
        raw = STORE.get(f"template:{req.user_id}")
        if raw is None:
            raise HTTPException(status_code=404, detail="No enrolled template for user_id")

        template = deserialize_template(raw)
        public_key = paillier.PaillierPublicKey(n=template["public_key_n"])
        enc_vector = [_deserialize_encrypted_number(c) for c in template["enc_vector"]]
        enc_norm_sq = _deserialize_encrypted_number(template["enc_norm_sq"])
        server = PaillierServer(public_key)

        import numpy as np
        query_arr = np.array(req.query_plain, dtype=np.float64)

        enc_dist_sq = server.homomorphic_distance_sq(
            {"enc_vector": enc_vector, "enc_norm_sq": enc_norm_sq},
            query_arr,
        )

        return {
            "enc_distance_sq": _serialize_encrypted_number(enc_dist_sq, public_key),
            "public_key_n": str(public_key.n),
        }
    except HTTPException as e:
        raise e
    except Exception:
        raise _server_error("Verification")



@app.get("/health")
def health():
    return {"status": "ok", "enrolled_users": STORE.count(), "store_type": type(STORE).__name__}
