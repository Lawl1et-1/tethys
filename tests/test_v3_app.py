"""The app side of version 3: the model rule, the config switch, cancelling, and labels."""
import json
import threading
import time

import numpy as np
import pytest

from ancestral.generation.worker import Cancelled, Worker
from ancestral.service import Service, Unavailable
from ancestral.v3 import serve
from backend.jobs import Jobs

ready = pytest.mark.skipif(not serve.available(), reason="run scripts/v3_final.py and scripts/v3_ancestors.py first")


def node(svc, name):
    return next(k for k, n in svc.tree.nodes.items() if (n.name or "").startswith(name))


@pytest.fixture(scope="module")
def svc():
    return Service()


@ready
def test_the_model_in_use_is_the_one_the_final_test_allows(svc):
    f = json.loads(serve.FILES["final"].read_text("utf8"))
    won = f["winner"] != "old" and f["winner_minus_old"]["t95"][1] < 0
    assert svc.v3.live == (f["winner"] if won else "old")
    assert [m["key"] for m in svc.v3.models() if m["live"]] == [svc.v3.live]


@ready
def test_config_can_name_a_model_or_go_back_to_version_1(svc):
    assert serve.Ancestors("mean").live == "mean"
    with pytest.raises(ValueError, match="no estimates"):
        serve.Ancestors("nonsense")
    from ancestral.config import load_config

    c = load_config()
    c = {**c, "reconstruction": {**c["reconstruction"], "version": 1}}
    old = Service(c)
    assert old.v3 is None and old.calls_for(node(old, "Mysticeti")) == ("baleen_call",)


@ready
def test_baleen_ancestors_are_refused_with_the_reason(svc):
    with pytest.raises(Unavailable, match="seven baleen species"):
        svc.reconstruct(node(svc, "Mysticeti"), "auto", "clap")
    assert svc.reconstruct(node(svc, "Delphinidae"), "auto", "clap")["version"] == 3


@ready
def test_every_missing_estimate_gives_the_right_reason(svc):
    dolphins = set(svc.tree.nodes) & {i for i in svc.tree.nodes if node(svc, "Delphinidae") in svc.tree.path_to_root(i)}
    for i, n in svc.tree.nodes.items():
        why = svc.node_block(i)
        assert (why is None) == bool(svc.calls_for(i))
        if why and not n.is_tip:
            assert "baleen calls for baleen" not in why  # the wording of version 1
            assert (why == serve.ONE_SIDE) == (i in dolphins)
    only_whistles = next(i for i in svc.tree.nodes if svc.calls_for(i) == ("whistle",))
    with pytest.raises(Unavailable, match="no estimate for pulsed calls"):
        svc.pick_call(only_whistles, "pulsed")


@ready
def test_estimates_are_ordered_and_inside_their_intervals(svc):
    for call in svc.v3.calls_for(node(svc, "Delphinidae")):
        for t, f in svc.reconstruct(node(svc, "Delphinidae"), "auto", "clap", call)["features"].items():
            assert f["low"] < f["value"] < f["high"], t


def test_a_running_job_stops_when_cancelled():
    jobs, seen = Jobs(), threading.Event()

    def work(progress):
        while not progress.cancelled():
            seen.set()
            time.sleep(0.01)
        raise Cancelled

    j = jobs.submit(work)
    assert seen.wait(5)
    jobs.cancel(j)
    for _ in range(200):
        if jobs.items[j]["state"] == "cancelled":
            break
        time.sleep(0.02)
    assert jobs.items[j]["state"] == "cancelled"


@pytest.mark.skipif(not (serve.ROOT / "models/tracks.pt").exists(), reason="no trained generator")
def test_generator_process_repeats_caches_and_cancels():
    w = Worker()
    try:
        q = {"kind": "pulsed", "traits": ["pulse_rate_hz", "peak_hz"], "mean": [6.0, 12.0], "sd": [1.0, 1.0], "extra": {}, "seed": 1, "draws": 6}
        none = lambda *_: None  # noqa: E731
        a = w.run("a", q, none, none, lambda: False)
        assert w.run("a", q, none, none, lambda: False) is a
        b = w.run("b", q, none, none, lambda: False)
        assert np.allclose(a[0]["audio"], b[0]["audio"])
        with pytest.raises(Cancelled):
            w.run("c", {**q, "draws": 32}, none, none, lambda: True)
        assert w.run("d", q, none, none, lambda: False)
    finally:
        w.close()
    assert not w.process.is_alive()
