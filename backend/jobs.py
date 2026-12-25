"""Background jobs. Stages are reported by the computation itself."""
from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from ancestral.service import Unavailable


class Jobs:
    KEEP = 50

    def __init__(self, workers: int = 2):
        self.pool = ThreadPoolExecutor(workers)
        self.items: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def submit(self, fn: Callable, **kw) -> str:
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "state": "queued", "stages": [], "result": None, "error": None, "started": time.time(), "seconds": None}
        self.items[jid] = job
        while len(self.items) > self.KEEP:
            self.items.popitem(last=False)

        def run():
            job["state"], t0 = "running", time.time()
            try:
                result = fn(**kw, progress=lambda s: job["stages"].append({"label": s, "at": round(time.time() - t0, 3)}))
                job["result"], final = result, "done"
            except (Unavailable, ValueError, KeyError) as e:
                job["error"], final = str(e).strip("'\""), "failed"
            except Exception as e:  # unexpected: visible to the user, traceback in the log
                import logging

                logging.getLogger("uvicorn.error").exception("job failed")
                job["error"], final = f"Unexpected {type(e).__name__}. See the server log.", "failed"
            job["seconds"] = round(time.time() - t0, 2)
            job["state"] = final

        self.pool.submit(run)
        return jid
