"""Build results/v2/listen/index.html: judge a random sample of call labels by ear. Not for sharing, it holds recordings."""
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ancestral.config import RAW  # noqa: E402
from ancestral.preprocessing.audio import load, resample  # noqa: E402
from ancestral.v2.calls import _snr  # noqa: E402
from ancestral.v2.clean import remove_hum  # noqa: E402

N = {"whistle": 14, "pulsed": 12, "click": 6, "baleen_call": 8}
NAMES = {"whistle": "Whistle", "pulsed": "Pulsed call", "click": "Click", "baleen_call": "Baleen call"}


def clip(c) -> dict:
    x, sr = load(RAW / f"{c.record_id}.wav")
    x, _ = remove_hum(x[: int(30 * sr)], sr)
    if sr > 48000:
        x, sr = resample(x, sr, 48000), 48000
    a, z = max(0, int((c.start - 0.4) * sr)), min(len(x), int((c.end + 0.4) * sr))
    x = x[a:z]
    baleen = c.kind == "baleen_call"
    f, t, S = _snr(x, sr, max(0.092, 256 / sr) if baleen else 0.021, 10 if baleen else 200, 20000)
    fig = plt.figure(figsize=(6.4, 2.4), dpi=80, facecolor="#07131f")
    ax = fig.add_axes([0.09, 0.14, 0.89, 0.8], facecolor="#07131f")
    ax.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-3), vmin=0, vmax=32, cmap="magma", shading="nearest")
    top = min(f[-1] / 1000, max(4 * np.nan_to_num(c.high_hz, nan=2000) / 1000, 0.2)) if baleen else f[-1] / 1000
    ax.set_ylim(0, top)
    s = a / sr
    for v in (c.start - s, c.end - s):
        ax.axvline(v, color="#6fd3cf", lw=1.2)
    ax.tick_params(colors="#9fb4c4", labelsize=8)
    ax.set_ylabel("kHz", color="#9fb4c4", fontsize=8)
    b = io.BytesIO()
    fig.savefig(b, format="png")
    plt.close(fig)
    peak = np.abs(x).max() + 1e-9
    speed = 10 if baleen and np.nan_to_num(c.low_hz, nan=99) < 40 else 4 if baleen and np.nan_to_num(c.low_hz, nan=300) < 200 else 1
    w = io.BytesIO()
    y = np.tile(x, 1) / peak * 0.8
    rate = int(sr * speed)
    if rate < 8000 or rate > 48000:
        y, rate = resample(y.astype(np.float32), rate, 16000 if rate < 8000 else 48000), 16000 if rate < 8000 else 48000
    sf.write(w, y, rate, format="WAV", subtype="PCM_16")
    e = lambda q: base64.b64encode(q.getvalue()).decode()  # noqa: E731
    return {"id": f"{c.record_id}-{c.kind}-{c.start:.2f}", "kind": NAMES[c.kind], "species": c.species, "speed": speed, "img": e(b), "wav": e(w)}


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Check the call labels</title>
<style>body{margin:0;background:#050d16;color:#dbe7ef;font:16px/1.5 system-ui,sans-serif}main{max-width:660px;margin:0 auto;padding:32px 20px 80px}
h1{font:500 28px/1.2 Georgia,serif;margin:0 0 8px}p{color:#a9bccb;margin:0 0 16px}article{border-top:1px solid #1b2c3b;padding:24px 0}
h2{font-size:18px;margin:0;font-weight:600}h2+p{margin:2px 0 12px;font-size:14px}img{width:100%;display:block}audio{width:100%;margin:12px 0}
button{background:#0f2231;color:#dbe7ef;border:1px solid #2b4356;border-radius:3px;padding:9px 16px;font:inherit;margin-right:8px;cursor:pointer;box-shadow:0 2px 0 #02070c}
button:active{transform:translateY(2px);box-shadow:none}button[aria-pressed=true]{background:#1f5a5e;border-color:#6fd3cf}button:focus-visible{outline:2px solid #6fd3cf;outline-offset:2px}
#bar{position:sticky;top:0;background:#050d16;padding:12px 0;border-bottom:1px solid #1b2c3b}</style>
<main><h1>Check the call labels</h1><p>Listen to the part between the two vertical lines and say whether the label fits. The clips were picked at random. Your answers stay in this browser until you save them.</p>
<div id="bar"><span id="n"></span> <button id="save">Save answers</button></div><div id="list"></div></main>
<script>const D=__DATA__,K='av-label-check',A=JSON.parse(localStorage.getItem(K)||'{}'),L=document.getElementById('list');
function count(){const v=Object.values(A);document.getElementById('n').textContent=`${v.length} of ${D.length} judged, ${v.filter(x=>x=='Right').length} right, ${v.filter(x=>x=='Wrong').length} wrong `}
D.forEach(d=>{const a=document.createElement('article');a.innerHTML=`<h2>${d.kind}</h2><p>${d.species}${d.speed>1?`. Played ${d.speed} times faster, because the call is too low to hear`:''}</p><img alt="Spectrogram of the clip" src="data:image/png;base64,${d.img}"><audio controls src="data:audio/wav;base64,${d.wav}"></audio>`;
['Right','Wrong','Not sure'].forEach(t=>{const b=document.createElement('button');b.textContent=t;b.setAttribute('aria-pressed',A[d.id]==t);b.onclick=()=>{A[d.id]=t;localStorage.setItem(K,JSON.stringify(A));a.querySelectorAll('button').forEach(q=>q.setAttribute('aria-pressed',q==b));count()};a.append(b)});L.append(a)});
document.getElementById('save').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify(D.map(d=>({id:d.id,label:d.kind,species:d.species,answer:A[d.id]||null})),null,1)],{type:'application/json'}));const l=document.createElement('a');l.href=u;l.download='label_check.json';l.click()};count()</script></html>"""

if __name__ == "__main__":
    folder = ROOT / "data/v2_fixed"
    calls = pd.read_parquet(folder / "calls.parquet")
    rec = pd.read_parquet(folder / "recordings.parquet")
    calls = calls.merge(rec[rec.excluded.isna()][["record_id", "species"]], on="record_id")
    picks = []
    for k, n in N.items():
        q = calls[calls.kind == k].drop_duplicates("record_id").sample(frac=1, random_state=11)
        picks.append(q.groupby("species").head(1).head(n))  # as many species as possible
    items = [clip(c) for c in pd.concat(picks).itertuples()]
    out = ROOT / "results/v2/listen"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(items)), encoding="utf8")
    print(len(items), "clips", round((out / "index.html").stat().st_size / 1e6, 1), "MB")
