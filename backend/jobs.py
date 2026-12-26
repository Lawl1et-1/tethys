"""Background jobs. Stages are reported by the computation itself."""
from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from ancestral.generation.worker import Cancelled
from ancestral.service import Unavailable


class Progress:
    """Called with the name of a stage as it starts."""

    def __init__(self, job: dict):
        self.job, self.t0 = job, time.time()

    def __call__(self, label: str):
        self.job["stages"].append({"label": label, "at": round(time.time() - self.t0, 3)})

    def part(self, f: float):
        self.job["part"] = round(float(f), 3)

    def cancelled(self) -> bool:
        return self.job["cancel"]


class Jobs:
    KEEP = 50

    def __init__(self, workers: int = 2):
        self.pool = ThreadPoolExecutor(workers)
        self.sound = ThreadPoolExecutor(2)  # these only wait for the generator, and must not hold up the rest
        self.items: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def submit(self, fn: Callable, sound: bool = False, **kw) -> str:
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "state": "queued", "stages": [], "result": None, "error": None, "started": time.time(), "seconds": None, "part": None, "cancel": False}
        self.items[jid] = job
        while len(self.items) > self.KEEP:
            self.items.popitem(last=False)

        def run():
            if job["cancel"]:
                job["state"] = "cancelled"
                return
            job["state"], t0 = "running", time.time()
            try:
                result = fn(**kw, progress=Progress(job))
                job["result"], final = result, "done"
            except Cancelled:
                final = "cancelled"
            except (Unavailable, ValueError, KeyError) as e:
                job["error"], final = str(e.args[0]) if e.args else str(e), "failed"
            except Exception as e:  # unexpected: visible to the user, traceback in the log
                import logging

                logging.getLogger("uvicorn.error").exception("job failed")
                job["error"], final = f"Unexpected {type(e).__name__}. See the server log.", "failed"
            job["seconds"] = round(time.time() - t0, 2)
            job["state"] = final

        (self.sound if sound else self.pool).submit(run)
        return jid

    def cancel(self, jid: str):
        self.items[jid]["cancel"] = True
