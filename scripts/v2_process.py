"""Version 2 data: remove hum, find calls, apply the physical exclusions of docs/PROTOCOL_V2.md."""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ancestral.config import PROCESSED, RAW  # noqa: E402
from ancestral.preprocessing.audio import load  # noqa: E402
from ancestral.v2.calls import FEATURES, UPPER, find_calls, noise_features  # noqa: E402
from ancestral.v2.clean import remove_hum  # noqa: E402

STRICT = "--frozen" not in sys.argv  # --frozen rebuilds the data of the frozen benchmark
OUT = ROOT / "data" / ("v2_fixed" if STRICT else "v2")
REF = json.loads((ROOT / "data/reference/southall2019.json").read_text())["species"]
BALEEN = {s for s, v in REF.items() if v[1] is None and s.split()[0] in ("Balaena", "Balaenoptera", "Eschrichtius", "Eubalaena", "Megaptera")}
NO_ANIMAL = re.compile(r"\b(no (whale|animal|dolphin)s?( sounds?)?\b|nothing heard|narration only|voices? only|ambient only|noise only|calibration)", re.I)
OTHER = {"humpback": "Megaptera", "finback|fin whale": "Balaenoptera physalus", "minke": "Balaenoptera acutorostrata", "bowhead": "Balaena",
         "right whale": "Eubalaena", "gr[ae]y whale": "Eschrichtius", "sperm whale": "Physeter", "beluga|white whale": "Delphinapterus", "narwhal": "Monodon",
         "killer whale": "orca|crassidens", "pilot whale": "Globicephala"}  # fmt: skip


def wrong_sound(species: str, note: str) -> str | None:
    if NO_ANIMAL.search(note):
        return "no animal sound"
    for word, own in OTHER.items():
        if re.search(rf"\b({word})s?\b", note, re.I) and not re.search(own, species):
            return f"names another animal ({word.split('|')[0]})"
    return None


def one(job):
    rid, species = job
    group = "baleen" if species in BALEEN else "toothed"
    x, sr = load(RAW / f"{rid}.wav")
    x = x[: int(30 * sr)]
    x, hum = remove_hum(x, sr)
    calls, _ = find_calls(x, sr, group, STRICT)
    base = {"record_id": rid, "hum": len(hum), "cut": bool(calls) and group == "baleen" and float(np.median([c.features.get("edge", 0.0) for c in calls])) >= 0.5}
    rows = [{**base, "kind": c.kind, "start": c.start, "end": c.end, **{k: v for k, v in c.features.items() if k != "edge"}} for c in calls]
    noise = [{**base, "kind": k, **noise_features(x, sr, k)} for k in (("baleen_call",) if group == "baleen" else ("whistle", "pulsed"))]
    return base, rows, noise


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(PROCESSED / "features.parquet")
    d = d[d.status == "ok"][["record_id", "session", "species", "note", "call_type", "q_sample_rate", "date"]].rename(columns={"q_sample_rate": "rate"})
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(one, zip(d.record_id, d.species), chunksize=16))
    rec = d.merge(pd.DataFrame([r[0] for r in res]), on="record_id")
    calls, noise = pd.DataFrame([c for r in res for c in r[1]]), pd.DataFrame([c for r in res for c in r[2]])
    rec["excluded"] = [wrong_sound(s, n or "") for s, n in zip(rec.species, rec.note)]
    rec.loc[rec.species == "Phocoena phocoena", "excluded"] = "clicks lie above the file's band"
    rec.loc[rec.species == "Physeter catodon", "excluded"] = "clicks only"
    top = 0.45 * rec.rate / 1000
    need = np.array([min(20.0, (REF[s][0] or [0, 20])[1]) for s in rec.species])
    short = top < 0.9 * need
    rec["truncated"] = np.where(rec.species.isin(BALEEN), short & rec.cut, short)
    n = calls.groupby(["record_id", "kind"]).size().unstack(fill_value=0).reindex(rec.record_id, fill_value=0).reset_index(drop=True)
    for k in ("whistle", "pulsed", "click", "baleen_call"):
        rec[k] = n[k] if k in n else 0
    has = rec[["whistle", "pulsed", "click", "baleen_call"]].to_numpy() > 0
    names = np.array(["whistle", "pulsed", "click", "baleen_call"])
    rec["label"] = [" + ".join(names[h]) or "unknown" for h in has]
    F = list(FEATURES)
    cut = set(rec.record_id[rec.truncated])
    for t in (calls, noise):
        for k in F:
            if k not in t:
                t[k] = np.nan
        t.loc[t.record_id.isin(cut), [f for f in F if f in UPPER]] = np.nan
    med = calls[calls.kind != "click"].groupby(["record_id", "kind"], as_index=False)[F].median()
    keep = rec[rec.excluded.isna()][["record_id", "session", "species", "rate"]]
    keep.merge(med, on="record_id").to_parquet(OUT / "measured.parquet")
    keep.merge(noise[["record_id", "kind", *F]], on="record_id").to_parquet(OUT / "noise.parquet")
    rec.to_parquet(OUT / "recordings.parquet")
    calls.to_parquet(OUT / "calls.parquet")
    print("clips", len(rec), "with hum", int((rec.hum > 0).sum()), "excluded", rec.excluded.value_counts().to_dict(), "truncated", int((rec.truncated & rec.excluded.isna()).sum()))
