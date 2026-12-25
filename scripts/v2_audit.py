"""Write results/v2/AUDIT.md: what each species' files can and cannot hold."""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
rec, m = pd.read_parquet(R / "data/v2/recordings.parquet"), pd.read_parquet(R / "data/v2/measured.parquet")
ref = json.loads((R / "data/reference/southall2019.json").read_text())
used = json.loads((R / "results/v2/benchmark.json").read_text())["species"]
k = lambda v: "not given" if not v else f"{v[0]:g}" if v[0] == v[1] else f"{v[0]:g} to {v[1]:g}"  # noqa: E731
rows = []
for s, g in rec.groupby("species"):
    kinds = [n.replace("_", " ") for n, sp in used.items() if s in sp]
    why = g.excluded.dropna().value_counts()
    note = ", ".join(kinds) if kinds else (why.index[0] if len(why) and why.iloc[0] == len(g) else "too few whistles or pulsed calls found")
    rows.append(f"| {s} | {len(g)} | {g.session.nunique()} | {g.rate.min() / 1000:.1f} to {g.rate.max() / 1000:.1f} | {0.45 * g.rate.median() / 1000:.1f} | {k(ref['species'][s][0])} | {k(ref['species'][s][1])} | {int((g.truncated & g.excluded.isna()).sum())} | {note} |")
t = rec[rec.species.isin(["Phocoena phocoena", "Physeter catodon"])].groupby("species").whistle.agg(lambda v: (v > 0).mean())
(R / "results/v2/AUDIT.md").write_text(f"""# Audit of the recordings

{len(rec)} usable clips of {rec.species.nunique()} species. All frequencies are in kHz. "Highest usable" is 0.45 of the median sample rate. Published ranges: {ref['source']}.

"Cut off" counts clips whose band stops too early for the call. Their upper-frequency features are missing, not guessed.

| Species | Clips | Tapes | Sample rate | Highest usable | Published calls | Published click peak | Cut off | Used for |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

- Steady 50 or 60 Hz hum was found and removed in {int((rec.hum > 0).sum())} clips.
- Clips left out because of their note: {int(rec.excluded.fillna('').str.contains('animal').sum())}.
- The whistle detector fires on {t['Physeter catodon']:.0%} of sperm whale and {t['Phocoena phocoena']:.0%} of harbour porpoise clips. Neither species whistles, so these are false alarms. Both are excluded.
""", encoding="utf8", newline="\n")
print((R / "results/v2/AUDIT.md").read_text(encoding="utf8")[-700:])
