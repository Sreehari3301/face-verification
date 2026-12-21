from __future__ import annotations
import base64
import hashlib
import hmac
import logging
import secrets
import time
from typing import Dict

logger = logging.getLogger(__name__)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from phe import paillier

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from edge.paillier_protocol import PaillierServer
from server.template_store import get_store, serialize_template, deserialize_template

app = FastAPI(title="Zero-Trust Facial Verification Server")

# SECURITY FIX: never combine allow_origins=["*"] with
# allow_credentials=True (browsers ignore it, and it invites credential
# leakage). Origins are configurable via ALLOWED_ORIGINS (comma-separated);
# the dashboard is served from the same origin, so "*" with no credentials
# is the safe default for local/Vercel use. Set ALLOWED_ORIGINS in
# production to the exact dashboard origin(s).
_ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pluggable store: in-memory locally, Upstash Redis (Vercel KV) in production.
# See server/template_store.py for why a plain dict breaks on serverless.
STORE = get_store()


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



class EnrollRequest(BaseModel):
    user_id: str
    public_key_n: int
    enc_vector: list[str]   # base64-serialized EncryptedNumbers
    enc_norm_sq: str        # base64-serialized EncryptedNumber
    password: str | None = None



class VerifyRequest(BaseModel):
    user_id: str
    # Raw (float) query embedding. The server-side PaillierServer quantizes
    # this internally via edge.paillier_protocol.quantize(), using the same
    # SCALE constant the client used at enrollment -- both sides must agree
    # on SCALE or the homomorphic result will be wrong. See threat-model note
    # in edge/paillier_protocol.py: this is the plaintext data the server
    # legitimately sees under this protocol variant.
    query_plain: list[float]


EMBEDDER = None

def get_embedder():
    global EMBEDDER
    if EMBEDDER is None:
        from edge.embedding import FaceEmbedder
        EMBEDDER = FaceEmbedder()
    return EMBEDDER


class EmbedBase64Request(BaseModel):
    image_base64: str


class ClientEnrollRequest(BaseModel):
    user_id: str
    public_key_n: str
    enc_vector: list[str]
    enc_norm_sq: str
    password: str



class UnpackRequest(BaseModel):
    enc_distance_sq: str


@app.get("/", response_class=HTMLResponse)
def read_root():
    dir_path = os.path.dirname(os.path.realpath(__file__))
    file_path = os.path.join(dir_path, "index.html")
    with open(file_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


@app.post("/api/embed")
def extract_embedding_base64(req: EmbedBase64Request):
    try:
        import base64
        from PIL import Image
        import io
        
        data = req.image_base64
        if "," in data:
            data = data.split(",")[1]
        img_bytes = base64.b64decode(data)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        
        embedder = get_embedder()
        emb = embedder.embed(image)
        return {"embedding": emb.tolist()}
    except ModuleNotFoundError as e:
        raise HTTPException(
            status_code=501,
            detail=f"Server-side embedding is omitted in serverless build (PyTorch disabled for lightweight Vercel deployment). Client-side embedding is used: {str(e)}"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding extraction failed: {str(e)}")


@app.get("/api/crypto/keygen")
def generate_keys(key_length: int = 1024):
    if key_length not in [1024, 2048]:
        raise HTTPException(status_code=400, detail="Invalid key length. Use 1024 or 2048.")
    public_key, private_key = paillier.generate_paillier_keypair(n_length=key_length)
    return {
        "public_key_n": str(public_key.n),
        "private_key_p": str(private_key.p),
        "private_key_q": str(private_key.q)
    }


@app.post("/api/client/enroll")
def client_enroll(req: ClientEnrollRequest):
    try:
        user_key = f"template:{req.user_id}"
        existing_raw = STORE.get(user_key)

        pw_hash = _hash_password(req.password) if req.password else ""

        if existing_raw:
            existing_template = deserialize_template(existing_raw)
            stored_hash = existing_template.get("password_hash")
            if stored_hash and not _verify_password(req.password or "", stored_hash):
                raise HTTPException(status_code=403, detail="Incorrect password. Cannot overwrite existing template.")

        pub_n = int(req.public_key_n)
        public_key = paillier.PaillierPublicKey(n=pub_n)
        
        enc_vector_b64 = []
        for c_str in req.enc_vector:
            enc_num = paillier.EncryptedNumber(public_key, int(c_str), 0)
            enc_vector_b64.append(_serialize_encrypted_number(enc_num, public_key))
            
        enc_norm_sq_num = paillier.EncryptedNumber(public_key, int(req.enc_norm_sq), 0)
        enc_norm_sq_b64 = _serialize_encrypted_number(enc_norm_sq_num, public_key)
        
        template_json = serialize_template(enc_vector_b64, enc_norm_sq_b64, pub_n, pw_hash)
        STORE.set(user_key, template_json)
        if hasattr(STORE, "increment_count") and not existing_raw:
            STORE.increment_count()
            
        return {"status": "enrolled", "user_id": req.user_id, "dims": len(req.enc_vector)}
    except HTTPException as e:
        raise e
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Enrollment failed on server: {str(e)}")


from typing import Optional
from fastapi import Header

# SECURITY FIX (admin auth):
# - No default password. The old default was admin/admin123, published
#   in the UI itself. Set ADMIN_USER / ADMIN_PASSWORD in the environment
#   (Vercel: project Settings -> Environment Variables). If
#   ADMIN_PASSWORD is not set, a random 32-byte password is generated at
#   startup, never shown anywhere, and admin login is otherwise
#   unusable -- there is no password an attacker can guess.
# - The hardcoded "dev-admin-token" bypass is removed. It let anyone
#   list/delete every enrolled user and wipe the DB with one header.
# - Tokens are HMAC-signed and stateless (expiry + nonce + signature),
#   so a login survives page refresh, server restart, and serverless
#   cold starts until it expires (7 days) or the user locks it in the
#   UI. The signing secret comes from ADMIN_TOKEN_SECRET, falling back
#   to ADMIN_PASSWORD; rotate either to invalidate every token.
#   Change-credentials below is still only in-memory (see note).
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

ADMIN_TOKEN_TTL_SECONDS = 7 * 24 * 3600  # 7 days; Lock ends it sooner
_ADMIN_TOKEN_SECRET = (
    os.getenv("ADMIN_TOKEN_SECRET") or _ADMIN_PASSWORD_FROM_ENV or secrets.token_hex(32)
)
_ADMIN_TOKEN_KEY = hashlib.sha256(
    ("admin-token:" + _ADMIN_TOKEN_SECRET).encode()
).digest()


def _issue_admin_token(ttl_seconds: int = ADMIN_TOKEN_TTL_SECONDS) -> tuple[str, int]:
    expiry = int(time.time()) + ttl_seconds
    payload = f"{expiry}.{secrets.token_hex(16)}"
    signature = hmac.new(_ADMIN_TOKEN_KEY, payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}", expiry

class AdminLoginRequest(BaseModel):
    username: str
    password: str

class ChangeAdminCredsRequest(BaseModel):
    new_username: str
    new_password: str

@app.post("/api/admin/login")
def admin_login(req: AdminLoginRequest):
    # hmac.compare_digest: constant-time, so a wrong username/password
    # does not leak which field matched via timing.
    if hmac.compare_digest(req.username, ADMIN_USER) and hmac.compare_digest(
        req.password, ADMIN_PASS
    ):
        token, expires_at = _issue_admin_token()
        return {
            "success": True,
            "token": token,
            "expires_at": expires_at,
            "expires_in": ADMIN_TOKEN_TTL_SECONDS,
            "message": "Admin authenticated successfully",
        }
    raise HTTPException(status_code=401, detail="Invalid admin username or password.")

@app.post("/api/admin/change-credentials")
def change_admin_credentials(req: ChangeAdminCredsRequest, x_admin_token: Optional[str] = Header(None)):
    verify_admin_auth(x_admin_token)
    global ADMIN_USER, ADMIN_PASS
    if not req.new_username.strip() or not req.new_password.strip():
        raise HTTPException(status_code=400, detail="Username and password cannot be empty.")
    if len(req.new_password.strip()) < 8:
        raise HTTPException(status_code=400, detail="New password must be at least 8 characters.")
    ADMIN_USER = req.new_username.strip()
    ADMIN_PASS = req.new_password.strip()
    # NOTE: this change is in-memory only and is lost on restart / cold
    # start (the env credential returns). Set ADMIN_PASSWORD in the
    # environment for the durable credential. Existing signed tokens
    # stay valid until expiry/Lock; rotate ADMIN_TOKEN_SECRET (or
    # ADMIN_PASSWORD) to invalidate them all at once.
    return {"success": True, "message": "Admin credentials updated successfully (in-memory only; set ADMIN_PASSWORD env var for a durable change).", "username": ADMIN_USER}

def verify_admin_auth(x_admin_token: Optional[str] = Header(None)):
    # Stateless check: signature + expiry inside the token itself, so it
    # verifies the same after a restart / cold start (same env secret).
    parts = (x_admin_token or "").split(".")
    valid = False
    if len(parts) == 3:
        expiry_text, nonce, signature = parts
        expected = hmac.new(
            _ADMIN_TOKEN_KEY, f"{expiry_text}.{nonce}".encode(), hashlib.sha256
        ).hexdigest()
        try:
            valid = int(expiry_text) > time.time() and hmac.compare_digest(
                signature, expected
            )
        except ValueError:
            valid = False
    if not valid:
        raise HTTPException(status_code=401, detail="Admin authentication required to access database records.")


@app.get("/api/users")
def get_enrolled_users(x_admin_token: Optional[str] = Header(None)):
    verify_admin_auth(x_admin_token)
    try:
        users = STORE.list_users()
        return {"users": users, "count": len(users)}
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/client/exists/{user_id}")
def user_exists(user_id: str):
    try:
        raw = STORE.get(f"template:{user_id}")
        return {"exists": raw is not None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/client/delete/{user_id}")
def delete_user(user_id: str, x_admin_token: Optional[str] = Header(None)):
    verify_admin_auth(x_admin_token)
    try:
        deleted = STORE.delete(f"template:{user_id}")
        if not deleted:
            raise HTTPException(status_code=404, detail=f"User '{user_id}' not found")
        return {"status": "deleted", "user_id": user_id}
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/db/clear")
def clear_db(x_admin_token: Optional[str] = Header(None)):
    verify_admin_auth(x_admin_token)
    try:
        STORE.clear()
        return {"status": "cleared"}
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/client/unpack_distance")
def unpack_distance(req: UnpackRequest):
    try:
        enc_num = _deserialize_encrypted_number(req.enc_distance_sq)
        return {"ciphertext": str(enc_num.ciphertext())}
    except ValueError as e:
        # Malformed / non-JSON payload (including pickle) is a client
        # error, not a server error.
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Unpacking distance failed on server: {str(e)}")



@app.post("/enroll")
def enroll(req: EnrollRequest):
    """Stores a ciphertext template. Server never sees a raw embedding here."""
    try:
        user_key = f"template:{req.user_id}"
        existing_raw = STORE.get(user_key)

        pw_hash = _hash_password(req.password) if req.password else ""

        if existing_raw:
            existing_template = deserialize_template(existing_raw)
            stored_hash = existing_template.get("password_hash")
            if stored_hash and not _verify_password(req.password or "", stored_hash):
                raise HTTPException(status_code=403, detail="Incorrect password. Cannot overwrite existing template.")

        template_json = serialize_template(req.enc_vector, req.enc_norm_sq, req.public_key_n, pw_hash)
        STORE.set(user_key, template_json)
        if hasattr(STORE, "increment_count") and not existing_raw:
            STORE.increment_count()

        return {"status": "enrolled", "user_id": req.user_id, "dims": len(req.enc_vector)}
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enrollment failed: {str(e)}")



@app.post("/verify")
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
            "enc_distance_sq": _serialize_encrypted_number(enc_dist_sq, public_key)
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Verification failed on server: {str(e)}")



@app.get("/health")
def health():
    return {"status": "ok", "enrolled_users": STORE.count(), "store_type": type(STORE).__name__}
