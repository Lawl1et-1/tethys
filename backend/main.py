"""HTTP layer. Run: uvicorn backend.main:app --port 8017"""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Query, Request, Response  # noqa: E402
from fastapi.middleware.gzip import GZipMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from ancestral.service import Service, Unavailable  # noqa: E402
from backend.jobs import Jobs  # noqa: E402

@asynccontextmanager
async def life(_: FastAPI):
    """The generator loads while the visitor reads, and closes with the server."""
    if service.v3 and service.generation_status()["available"] and not os.environ.get("AV_NO_WORKER"):
        service.v3.worker  # noqa: B018
    yield
    if service.v3 and "worker" in service.v3.__dict__:
        service.v3.worker.close()


app = FastAPI(title="Ancestral Voice", version="0.3.0", lifespan=life)
app.add_middleware(GZipMiddleware, minimum_size=2000)
service, jobs = Service(), Jobs()

Method = Literal["auto", "brownian", "pagel", "ou", "weighted", "nearest", "global", "old", "b", "b_trees", "b_trees_size", "average", "full", "mean"]
Call = Literal["all", "whistle", "pulsed", "baleen_call"]


@app.exception_handler(Unavailable)
def _unavailable(_: Request, e: Unavailable):
    return JSONResponse({"detail": str(e)}, 409)


@app.exception_handler(KeyError)
def _missing(_: Request, e: KeyError):
    return JSONResponse({"detail": str(e).strip("'\"")}, 404)


class ReconstructRequest(BaseModel):
    node: str
    method: Method = "auto"
    model: str = "clap"
    call: Call = "all"


class GenerateRequest(BaseModel):
    node: str
    method: Method = "auto"
    call: Call = "all"
    seed: int = Field(0, ge=0, le=10**6)


class ValidateRequest(BaseModel):
    species: str
    model: str = "clap"
    call: Call = "all"


@app.get("/api/status")
def status():
    return service.status()


@app.get("/api/tree")
def tree():
    return service.tree_view()


@app.get("/api/recordings")
def recordings(species: str | None = None, call: Call = "all"):
    return service.recordings(species, call)


@app.get("/api/recordings/{rid}")
def recording(rid: str):
    service.recording(rid)
    return service.recording_view(rid)


@app.get("/api/recordings/{rid}/audio")
def audio(rid: str, speed: float = Query(1.0, ge=0.1, le=30)):
    return Response(service.audio(rid, speed), media_type="audio/wav", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/species/{species}")
def species_view(species: str):
    return service.species_view(species)


@app.get("/api/embeddings/{model}")
def embeddings(model: str):
    return service.embedding_map(model)


@app.get("/api/experiments")
def experiments():
    return service.experiments()


@app.post("/api/reconstruct", status_code=202)
def start_reconstruct(r: ReconstructRequest):
    service.node_block(r.node)  # unknown nodes fail immediately
    return {"job": jobs.submit(service.reconstruct, **r.model_dump())}


@app.post("/api/generate", status_code=202)
def start_generate(r: GenerateRequest):
    if why := service.generation_block(r.node):
        raise Unavailable(why)
    return {"job": jobs.submit(service.generate, **r.model_dump())}


@app.post("/api/validate", status_code=202)
def start_validate(r: ValidateRequest):
    return {"job": jobs.submit(service.validate, **r.model_dump())}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in jobs.items:
        raise HTTPException(404, "This job has expired. Run it again.")
    return jobs.items[jid]


@app.post("/api/jobs/{jid}/cancel", status_code=202)
def cancel(jid: str):
    if jid not in jobs.items:
        raise HTTPException(404, "This job has expired.")
    jobs.cancel(jid)
    return {"ok": True}


DIST = ROOT / "frontend/dist"
LABEL_CHECK = ROOT / "results/v2/listen/index.html"  # built by scripts/v2_listen.py, this machine only


@app.get("/check-labels", include_in_schema=False)
def check_labels():
    if not LABEL_CHECK.exists():
        raise HTTPException(404, "Run scripts/v2_listen.py first.")
    return FileResponse(LABEL_CHECK)


@app.get("/{path:path}", include_in_schema=False)
def app_files(path: str):
    """Serve the built frontend; unknown routes go to the single-page app."""
    if path.startswith("api/"):
        raise HTTPException(404, "Unknown endpoint")
    f = (DIST / path).resolve()
    if path and f.is_file() and f.is_relative_to(DIST):
        return FileResponse(f)
    if (DIST / "index.html").exists():
        return FileResponse(DIST / "index.html")
    return JSONResponse({"detail": "Frontend not built. Run npm run build in frontend/."}, 503)
