import io
import time

import pytest
import soundfile as sf
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def api(synthetic_dataset):
    from backend.main import app

    return TestClient(app)


def finish(api, r):
    assert r.status_code == 202, r.text
    for _ in range(300):
        j = api.get(f"/api/jobs/{r.json()['job']}").json()
        if j["state"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


@pytest.fixture(scope="module")
def delphinidae(api):
    return next(n["id"] for n in api.get("/api/tree").json()["nodes"] if (n["name"] or "").startswith("Delphinidae"))


def test_status_and_tree(api):
    s = api.get("/api/status").json()
    assert s["species"] == 8 and s["recordings"] == 64
    nodes = api.get("/api/tree").json()["nodes"]
    assert sum(n["species"] is not None for n in nodes) == 87


def test_recordings_filter_audio_and_view(api):
    r = api.get("/api/recordings", params={"species": "Orcinus orca", "call": "whistle"}).json()
    assert len(r) == 6 and {x["call_type"] for x in r} == {"tonal", "mixed"}
    rid = r[0]["record_id"]
    x, sr = sf.read(io.BytesIO(api.get(f"/api/recordings/{rid}/audio").content))
    assert sr == 48000 and abs(len(x) / sr - 0.5) < 0.01
    fast = sf.info(io.BytesIO(api.get(f"/api/recordings/{rid}/audio", params={"speed": 2}).content))
    assert abs(fast.duration - 0.25) < 0.01
    assert abs(api.get(f"/api/recordings/{rid}").json()["scalars"]["dominant_hz"] - 1500) < 300


@pytest.mark.parametrize("method", ["brownian", "pagel", "ou", "weighted", "nearest", "global"])
def test_reconstruct_version_1(api, delphinidae, method, monkeypatch):
    """The first version stays one config switch away, so it stays tested."""
    from backend import main

    monkeypatch.setattr(main.service, "v3", None)
    j = finish(api, api.post("/api/reconstruct", json={"node": delphinidae, "method": method}))
    assert j["state"] == "done", j["error"]
    f = j["result"]["features"]["dominant_hz"]
    assert 400 < f["value"] < 9000 and len(j["stages"]) == 4
    if method in ("brownian", "pagel", "ou"):
        assert f["low"] < f["value"] < f["high"]
    else:
        assert f["low"] is None and any("uncertain" in w for w in j["result"]["warnings"])


def test_validate(api):
    j = finish(api, api.post("/api/validate", json={"species": "Grampus griseus"}))
    assert j["state"] == "done", j["error"]
    assert j["result"]["evidence_species"] == 7 and "equipment" in j["result"]["methods"]


def test_refusals_are_explained(api):
    assert api.get("/api/recordings/nope").status_code == 404
    assert api.post("/api/reconstruct", json={"node": "nope"}).status_code == 404
    assert api.post("/api/reconstruct", json={"node": "n0", "method": "magic"}).status_code == 422
    tree = api.get("/api/tree").json()["nodes"]
    root = next(n["id"] for n in tree if n["parent"] is None)
    r = api.post("/api/generate", json={"node": root})
    assert r.status_code == 409 and "different instruments" in r.json()["detail"]
    j = finish(api, api.post("/api/reconstruct", json={"node": "t_Orcinus_orca"}))
    assert j["state"] == "failed" and "living species" in j["error"]


def test_only_comparable_voices_are_reconstructed(api, delphinidae):
    nodes = {(n["name"] or "").split(" ")[0]: n for n in api.get("/api/tree").json()["nodes"] if n["species"] is None}
    assert nodes["Delphinidae"]["calls"] == ["whistle", "pulsed"]
    for name in ("Crown", "Odontoceti", "Delphinoidea"):
        assert not nodes[name]["reconstruct"] and nodes[name]["calls"] == []
    j = finish(api, api.post("/api/reconstruct", json={"node": delphinidae, "call": "baleen_call"}))
    assert j["state"] == "failed" and "whistles or pulsed" in j["error"]
    j = finish(api, api.post("/api/reconstruct", json={"node": delphinidae}))
    assert j["result"]["call"] == "whistle" and "Southall" in j["result"]["clicks"]["source"]


def test_files_outside_the_build_are_not_served(api):
    assert "fastapi" not in api.get("/..%2f..%2frequirements.txt").text
