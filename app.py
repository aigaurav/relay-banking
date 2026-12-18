"""FastAPI service for a single team using synthetic support tickets."""

import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBasic
from pydantic import BaseModel, Field, field_validator

from dataset import ROOT, REPORTS
from routing import Engine
from store import Queue

auth = HTTPBasic(auto_error=False)
lock = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine()
    # Initialize kernels before accepting traffic so startup is excluded from request latency.
    app.state.engine.route("My card payment was declined")
    app.state.queue = Queue(os.getenv("QUEUE_DB", str(ROOT / "runtime/queue.sqlite")))
    yield


app = FastAPI(title="Relay · Banking support", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def protect(request: Request, call_next):
    password = os.getenv("RELAY_PASSWORD")
    if request.url.path != "/health":
        if password:
            credentials = await auth(request)
            if (
                not credentials
                or credentials.username != "reviewer"
                or not secrets.compare_digest(
                    credentials.password.encode(), password.encode()
                )
            ):
                return JSONResponse(
                    {"detail": "Sign in as reviewer"},
                    401,
                    headers={"WWW-Authenticate": 'Basic realm="Relay"'},
                )
        elif request.url.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
            "testserver",
        } or (
            request.client
            and request.client.host not in {"127.0.0.1", "::1", "testclient"}
        ):
            return JSONResponse({"detail": "Set RELAY_PASSWORD for remote access"}, 403)
        if (
            request.method == "POST"
            and request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse({"detail": "Cross-site requests blocked"}, 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


class Message(BaseModel):
    message: str = Field(min_length=1, max_length=500)

    @field_validator("message")
    @classmethod
    def clean(cls, v):
        if not any(c.isalpha() for c in v):
            raise ValueError("Enter a message with words.")
        return v.strip()


class Resolution(BaseModel):
    intent: str


@app.get("/health")
def health():
    return {"ready": hasattr(app.state, "engine")}


@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")


@app.get("/comparison")
def comparison():
    return FileResponse(REPORTS / "comparison.html")


@app.get("/api/overview")
def overview():
    e = app.state.engine
    return dict(
        audit=json.loads((REPORTS / "audit.json").read_text()),
        names=e.names,
        policy={k: v for k, v in e.policy.items() if k != "reference"},
        stats=app.state.queue.stats(e.names, e.policy["reference"], e.policy["sha256"]),
    )


@app.post("/api/tickets", status_code=201)
def submit(payload: Message):
    e = app.state.engine
    start = time.perf_counter()
    with lock:
        result = e.route(payload.message)
    ms = round(1000 * (time.perf_counter() - start), 2)
    ticket = app.state.queue.insert(payload.message, result, ms, e.policy["sha256"])
    return dict(id=ticket, latency=ms, **result)


@app.post("/api/explain")
def explain(payload: Message):
    with lock:
        return app.state.engine.explain(payload.message)


@app.get("/api/tickets")
def tickets(status: Literal["pending", "resolved", "routed"] = "pending"):
    return app.state.queue.list(status)


@app.post("/api/tickets/{ticket}/resolve")
def resolve(ticket: int, payload: Resolution):
    if payload.intent not in [*app.state.engine.names, "out_of_scope"]:
        raise HTTPException(422, "Unknown intent")
    if not app.state.queue.resolve(ticket, payload.intent):
        raise HTTPException(409, "Ticket is missing or already resolved")
    return {"id": ticket, "resolution": payload.intent}


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="assets")
