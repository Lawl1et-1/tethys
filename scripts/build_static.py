"""Build the public site. It needs no server: sounds, answers and generated voices are files made in advance.

Start the app on port 8017, then: python scripts/build_static.py audio|answers|site
Finished files are kept in WORK, so a stopped run continues where it was.
"""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import soundfile as sf

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from ancestral.preprocessing.audio import load, resample  # noqa: E402

APP, WORK, DRAWS = "http://localhost:8017", Path(os.environ.get("AV_SITE", R.parent / "av-site")), 6
REPO = "https://github.com/Lawl1et-1/ancestral-voice"
MODERN = {"bottlenose_dolphin_Azores": ("Tursiops truncatus", "Bottlenose dolphin", "Azores"), "bottlenose_dolphin_Eastern_Mediterranean": ("Tursiops truncatus", "Bottlenose dolphin", "Eastern Mediterranean"),
          "common_dolphin_Eastern_Mediterranean": ("Delphinus delphis", "Common dolphin", "Eastern Mediterranean"), "rissos_dolphin_Azores": ("Grampus griseus", "Risso's dolphin", "Azores")}  # fmt: skip


def mp3(y, sr, level=0.6) -> bytes:
    b = io.BytesIO()
    sf.write(b, y, sr, format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="VARIABLE", compression_level=level)
    return b.getvalue()


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", s)


def encode(job):
    """The same steps as Service.audio: another speed is another sample rate, then 48 kHz."""
    path, rid, speeds = job
    todo = [s for s in speeds if not (WORK / f"audio/{rid}_{s:g}.mp3").exists()]
    if todo:
        x, sr = load(Path(path))
        for s in todo:
            y = resample(x[: int(60 * sr)], int(np.clip(sr * s, 1000, 400000)), 48000)
            (WORK / f"audio/{rid}_{s:g}.mp3").write_bytes(mp3(y / (np.abs(y).max() + 1e-9) * 0.8, 48000))
    return len(todo)


def modern():
    return [(f, slug(f"{k[:4]}_{'med' if 'Med' in k else 'az'}_{f.stem}"), k) for k in MODERN for f in sorted((R / "data/external" / k).rglob("*.wav"))]


def audio():
    (WORK / "audio").mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), f.stem, [1, 4, 10] + ([0.25] if sf.info(f).samplerate > 48000 else [])) for f in sorted((R / "data/raw").glob("*.wav"))]
    jobs += [(str(f), f.stem, [1]) for d in ("raw_extra", "locked/raw") for f in sorted((R / "data" / d).glob("*.wav"))]
    jobs += [(str(f), rid, [1]) for f, rid, _ in modern()]
    assert len({j[1] for j in jobs}) == len(jobs), "two recordings share a name"
    with ProcessPoolExecutor(4) as pool:
        n = sum(pool.map(encode, jobs, chunksize=8))
    files = list((WORK / "audio").glob("*.mp3"))
    print(len(jobs), "recordings,", n, "new files,", len(files), "in all,", sum(f.stat().st_size for f in files) // 10**6, "MB")


def get(path, body=None):
    with urlopen(Request(APP + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})) as f:
        return json.load(f)


def save(name, o):
    (WORK / f"data/{slug(name)}.json").write_text(json.dumps(o, separators=(",", ":")), encoding="utf8")


def run(job):
    kind, body = job
    name = "_".join([kind, *[str(body[k] // 1000 if k == "seed" else body[k]) for k in ("node", "species", "method", "call", "seed") if k in body]])
    if (WORK / f"data/{slug(name)}.json").exists():
        return None
    jid = get(f"/api/{kind}", body)["job"]
    while (j := get(f"/api/jobs/{jid}"))["state"] not in ("done", "failed", "cancelled"):
        time.sleep(0.05)
    if j["state"] != "done":
        save(name, {"refused": j.get("error")})
        return f"{name}: {j.get('error')}"
    for t in j["result"].get("takes", []) if kind == "generate" else []:
        y, sr = sf.read(io.BytesIO(base64.b64decode(t["audio"])))
        t["audio"] = base64.b64encode(mp3(y, sr, 0.2)).decode()
    save(name, j["result"])


def answers():
    (WORK / "data").mkdir(parents=True, exist_ok=True)
    status, tree = get("/api/status"), get("/api/tree")
    names, ids = [s["species"] for s in status["per_species"]], []
    for k in ("status", "tree", "experiments"):
        save(k, get(f"/api/{k}"))
    for m in status["models"]:
        try:
            save(f"embeddings/{m['key']}", get(f"/api/embeddings/{m['key']}"))
        except OSError as e:
            print("no embeddings for", m["key"], e)
    calls = ("all", "whistle", "pulsed", "baleen_call")
    for s in names:
        save(f"species/{s}", get(f"/api/species/{quote(s)}"))
        for c in calls:
            r = get(f"/api/recordings?species={quote(s)}&call={c}")
            save(f"recordings?species={s}&call={c}", r)
            ids += [x["record_id"] for x in r]
    ids = sorted(set(ids))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: save(f"recordings/{i}", get(f"/api/recordings/{i}")), [i for i in ids if not (WORK / f"data/{slug(f'recordings/{i}')}.json").exists()]))
    nodes, methods = [n for n in tree["nodes"] if n["reconstruct"]], [m["key"] for m in status["ancestor_models"]]
    each = [{"node": n["id"], "method": m, "call": c} for n in nodes for c in n["calls"] for m in methods]
    jobs = [("reconstruct", b) for b in each] + [("validate", {"species": s, "call": c, "model": status["models"][0]["key"]}) for s in names for c in calls]
    jobs += [("generate", {**b, "seed": k * 1000}) for k in range(DRAWS) for b in each]
    with ThreadPoolExecutor(2) as pool:
        bad = [r for r in pool.map(run, jobs) if r]
    print(len(ids), "recordings,", len(jobs), "answers, refused:", len(bad), *bad[:6], sep="\n")


def archive() -> dict:
    groups = {"main": "Main collection", "extra": "More cuts of the same tapes", "final": "Tapes of the final test", "modern": "Modern dolphin clips"}
    main_, rows = pd.read_parquet(R / "data/processed/features.parquet"), []
    names = main_.drop_duplicates("species").set_index("species").common_name.to_dict() | {s["species"]: s["common_name"] for s in get("/api/status")["per_species"]}
    for g, d, folder in (("main", main_, "raw"), ("extra", pd.read_parquet(R / "data/metadata/extra.parquet"), "raw_extra"), ("final", pd.read_parquet(R / "data/metadata/locked.parquet"), "locked/raw")):
        for r in d.itertuples():
            f = R / "data" / folder / f"{r.record_id}.wav"
            if not f.exists():
                continue
            i, t = sf.info(f), lambda v: "" if pd.isna(v) else re.sub(r"\s+", " ", str(v)).strip()
            rows.append([r.record_id, r.species, names.get(r.species) or re.sub(r"(?<=[a-z)])(?=[A-Z(])", " ", r.common_name), g, round(min(60, i.duration), 2), i.samplerate, t(r.date)[:10], t(r.location), t(r.note)])
    for f, rid, k in modern():
        i, (s, c, place) = sf.info(f), MODERN[k]
        rows.append([rid, s, names.get(s, c), "modern", round(i.duration, 2), i.samplerate, "", place, ""])
    docs = {"README": "README.md", "How the app is built": "docs/ARCHITECTURE.md", "Method": "docs/METHODOLOGY.md", "Validation": "docs/VALIDATION.md", "Limits": "docs/LIMITATIONS.md", "Sources and terms": "docs/DATA_SOURCES.md",
            "Protocol of version 2, written before the results": "docs/PROTOCOL_V2.md", "Protocol of version 3, written before the results": "docs/PROTOCOL_V3.md", "Work log": "docs/NIGHT_LOG.md", "Summary in French": "MORNING_SUMMARY.md",
            "Results of version 1": "experiments", "Results of version 2": "results/v2", "Results of version 3, with the final test": "results/v3", "Whale trees": "data/phylogeny", "Published call values, with their sources": "data/reference", "All the code": ""}  # fmt: skip
    media = {"home.jpg": "Home", "explorer.jpg": "The tree", "ancestors.jpg": "An ancestor's estimate", "listen.jpg": "A generated voice", "validation.jpg": "The final test", "method.jpg": "Method", "film.mp4": "Two minutes of the ocean", "tour.webm": "Tour of the app, before the new ocean",
             "ocean/orcas.jpg": "A pod of orcas",
             "ocean/meeting.jpg": "A mother and calf meet the school", "ocean/route-a-realtime.mp4": "Ocean trial A, drawn live (chosen)", "ocean/route-b-blender.mp4": "Ocean trial B, made in Blender"}  # fmt: skip
    files = json.loads((WORK / "files.json").read_text("utf8")) if (WORK / "files.json").exists() else []
    lab = {f.stem.removeprefix("recordings_") for f in (WORK / "data").glob("recordings_*.json")}
    return {"groups": groups, "rows": rows, "unmeasured": [r[0] for r in rows if r[3] == "main" and slug(r[0]) not in lab], "files": files, "documents": [[k, f"{REPO}/tree/main/{v}" if v else REPO] for k, v in docs.items()], "media": [{"src": k, "title": v} for k, v in media.items()]}


def site():
    save("archive", archive())
    out = WORK / "out"
    env = {**os.environ, "VITE_STATIC": "1"}
    subprocess.run(["npx", "vite", "build", "--base=/ancestral-voice/", f"--outDir={out}", "--emptyOutDir"], cwd=R / "frontend", env=env, check=True, shell=os.name == "nt")
    for d in ("audio", "data"):
        shutil.copytree(WORK / d, out / d, copy_function=os.link)
    shutil.copytree(R / "docs/media", out / "media")
    for page in ("explorer", "lab", "ancestors", "listen", "validation", "method", "archive"):
        # GitHub Pages serves lab.html at /lab. A folder would redirect to /lab/ and could lose "?species=".
        shutil.copy(out / "index.html", out / f"{page}.html")
    shutil.copy(out / "index.html", out / "404.html")
    (out / ".nojekyll").touch()
    n = [f.stat().st_size for f in out.rglob("*") if f.is_file()]
    print(len(n), "files,", sum(n) // 10**6, "MB, biggest", max(n) // 10**6, "MB")


if __name__ == "__main__":
    {"audio": audio, "answers": answers, "site": site}[sys.argv[1]]()
