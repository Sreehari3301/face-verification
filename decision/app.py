"""Run apart from the matching server: uvicorn decision.app:app --port 8001"""
import hmac
import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from decision.core import Decider

SECRET = os.environ["DECISION_SECRET"]
decider = Decider()
app = FastAPI(docs_url=None, openapi_url=None)


def _auth(secret: str) -> None:
    if not hmac.compare_digest(secret.encode(), SECRET.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized")


class DecideRequest(BaseModel):
    ciphertext: str = Field(pattern=r"^[0-9]{1,1300}$")
    dim: int = Field(ge=128, le=512)


@app.get("/public-key")
def public_key(x_decision_secret: str = Header("")):
    _auth(x_decision_secret)
    return {"n": str(decider.public_key.n)}


@app.post("/decide")
def decide(req: DecideRequest, x_decision_secret: str = Header("")):
    _auth(x_decision_secret)
    if req.dim not in (128, 512):
        raise HTTPException(status_code=422, detail="Unsupported dimension")
    return {"match": decider.decide(int(req.ciphertext), req.dim)}
