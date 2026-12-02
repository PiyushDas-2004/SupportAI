"""FastAPI service and demo web page."""

import threading
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import llm
from .pipeline import SupportPipeline

STATIC = Path(__file__).parent / "static"
state: dict = {}
actions: Counter = Counter()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["pipeline"] = SupportPipeline()
    threading.Thread(target=llm.warm_up, daemon=True).start()
    yield


app = FastAPI(title="SupportAI", version="0.1.0", lifespan=lifespan)


class Query(BaseModel):
    query: str = Field(max_length=5000)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": llm.MODEL if llm.enabled() else None}


@app.post("/api/triage")
def triage(body: Query) -> dict:
    result = state["pipeline"].handle(body.query)
    actions[result["action"]] += 1
    return result


@app.get("/api/stats")
def stats() -> dict:
    return dict(actions)
