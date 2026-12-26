"""The generator in its own process, so that a request never blocks the web server.

The process keeps the model on the GPU and four helpers that measure sounds.
It reports each finished step, stops between steps when asked to, and quits when
the server does.
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import queue
import threading
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np

HELPERS, DRAWS, KEEP = 4, 32, 3


GONE = "The sound generator stopped. Try again, it restarts by itself."


class Cancelled(Exception):
    pass


def _follow():
    """A helper leaves with the generator, even if that one was killed."""
    threading.Thread(target=lambda: (mp.parent_process().join(), os._exit(0)), daemon=True).start()


def _measure(a):
    from ancestral.generation.hear import heard

    i, q, kind, traits = a
    return i, heard(q, kind, traits)


def _warm(_):
    """Compile the detector once in each helper."""
    from ancestral.generation.hear import heard

    SR = 48000
    t = np.arange(SR // 2) / SR
    heard({"audio": np.sin(2 * np.pi * 8000 * t).astype(np.float32), "sr": SR}, "whistle", ["min_hz"])
    return True


def _serve(inbox, outbox, stop_id):
    from ancestral.generation.speak import Speaker, choose, requests

    try:
        os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")  # inherited by the helpers
        speaker, pool = Speaker(), ProcessPoolExecutor(HELPERS, mp_context=mp.get_context("spawn"), initializer=_follow)
        list(pool.map(_warm, range(HELPERS * 2)))
        outbox.put((0, "ready", None))
    except Exception as e:  # noqa: BLE001
        outbox.put((0, "broken", repr(e)))
        return
    parent = mp.parent_process()
    while parent.is_alive():
        try:
            job = inbox.get(timeout=2)
        except queue.Empty:
            continue
        if job is None:
            break
        n, p = job
        stop = lambda: stop_id.value == n  # noqa: E731, B023
        try:
            if stop():
                raise Cancelled
            outbox.put((n, "stage", f"Drawing {p['draws']} calls"))
            want = requests(p["kind"], p["traits"], np.array(p["mean"]), p["extra"], p["draws"])
            Q = speaker.draw(p["kind"], want, p["seed"], tick=lambda f: outbox.put((n, "part", 0.25 * f)))  # noqa: B023
            if stop():
                raise Cancelled
            outbox.put((n, "stage", "Measuring each one like a real recording"))
            work = [pool.submit(_measure, (i, {"audio": q["audio"], "sr": q["sr"]}, p["kind"], p["traits"])) for i, q in enumerate(Q)]
            got = [None] * len(Q)
            for k, f in enumerate(as_completed(work)):
                if stop():
                    for w in work:
                        w.cancel()
                    raise Cancelled
                i, v = f.result()
                got[i] = v
                outbox.put((n, "part", 0.25 + 0.75 * (k + 1) / len(Q)))
            outbox.put((n, "done", choose(Q, got, np.array(p["mean"]), np.array(p["sd"]), KEEP)))
        except Cancelled:
            outbox.put((n, "cancelled", None))
        except BrokenProcessPool:  # a helper died: leave, and the next request starts a new generator
            outbox.put((n, "error", GONE))
            break
        except Exception as e:  # noqa: BLE001
            outbox.put((n, "error", repr(e)))
    if not parent.is_alive():
        outbox.cancel_join_thread()  # nobody reads the answers any more
    pool.shutdown(cancel_futures=True)


class Worker:
    def __init__(self):
        c = mp.get_context("spawn")
        self.inbox, self.outbox, self.stop_id = c.Queue(), c.Queue(), c.Value("q", 0)
        self.process = c.Process(target=_serve, args=(self.inbox, self.outbox, self.stop_id), name="ancestral-voice-generator")
        self.process.start()
        self.count, self.box, self.ready, self.broken, self.started = itertools.count(1), {}, threading.Event(), None, time.time()
        self.cache: OrderedDict = OrderedDict()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        while self.process.is_alive():
            try:
                n, kind, v = self.outbox.get(timeout=1)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                break
            if n == 0:
                self.broken = v if kind == "broken" else None
                self.ready.set()
            elif n in self.box:
                self.box[n].put((kind, v))
        self.broken = self.broken or GONE
        self.ready.set()
        for q in list(self.box.values()):
            q.put(("error", self.broken))

    def run(self, key, payload: dict, stage, part, cancelled) -> list[dict]:
        """Blocks the calling thread, never the server. Raises Cancelled."""
        if key in self.cache:
            self.cache.move_to_end(key)
            stage("Already made for these settings")
            part(1.0)
            return self.cache[key]
        while not self.ready.wait(0.2):
            if cancelled():
                raise Cancelled
        if self.broken:
            raise RuntimeError(self.broken)
        n = next(self.count)
        q = self.box[n] = queue.Queue()
        try:
            self.inbox.put((n, {"draws": DRAWS, **payload}))
            while True:
                if cancelled():
                    self.stop_id.value = n
                try:
                    kind, v = q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if kind == "stage":
                    stage(v)
                elif kind == "part":
                    part(v)
                elif kind == "done":
                    self.cache[key] = v
                    while len(self.cache) > 40:
                        self.cache.popitem(last=False)
                    return v
                elif kind == "cancelled":
                    raise Cancelled
                else:
                    raise RuntimeError(v)
        finally:
            self.box.pop(n, None)

    @property
    def dead(self) -> bool:
        return self.broken is not None or not self.process.is_alive()

    def close(self):
        if self.process.is_alive():
            self.inbox.put(None)
            self.process.join(5)
            if self.process.is_alive():
                self.process.terminate()
