"""Which generator follows its instructions better, on tapes neither has heard?

Both are asked for the calls of the same unheard recordings and measured with the
same detector, one draw each, no picking. The error is in SDs between species.
Writes results/v3/generator.json.
"""
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "scripts")]
from ancestral.dataset import Evidence  # noqa: E402
from ancestral.generation import mel  # noqa: E402
from ancestral.generation.speak import Speaker, listen  # noqa: E402
from ancestral.generation.tracks import COND  # noqa: E402
from ancestral.generation.voice import VoiceModel  # noqa: E402
from ancestral.v3.data import to_log  # noqa: E402
from ancestral.v3.score import paired  # noqa: E402


def heard(x, sr, kind, traits):
    """Mean traits of the calls of this kind in a generated sound, or None."""
    c = [q for q in listen(x, sr) if q["kind"] == kind]
    return np.array([to_log(np.mean([q[t] for q in c]), t) for t in traits]) if c else None


def main():
    setup = json.loads((R / "results/v3/setup.json").read_text())
    old, new, ev = VoiceModel(), Speaker(), Evidence()
    pos = {r: i for i, r in enumerate(ev.rec.record_id)}
    d, _ = pickle.loads((R / "data/v3/tracks.pkl").read_bytes())
    d = d[d.record_id.isin([r for r in old.meta["held_out"] if r in pos])]
    assert not set(d.session) - {t for k in COND for t in new.meta[k]["held_out"]}
    out = {}
    for kind in COND:
        traits, sd = setup[kind]["traits"], np.array(list(setup[kind]["scale"].values()))
        g = d[d.kind == kind].groupby("record_id")
        ids = list(g.groups)
        want = np.stack([[to_log(g.get_group(r)[t].mean(), t) for t in COND[kind]] for r in ids])
        k = [COND[kind].index(t) for t in traits]
        A = new.draw(kind, want, seed=0)
        c = torch.from_numpy(np.stack([old.condition(np.where(np.isfinite(ev.S[pos[r]]), ev.S[pos[r]], old.meta["s_mean"].numpy()), ev.E["clap"][pos[r]]) for r in ids]))
        B = [mel.to_audio(mel.clean(im), 60) for im in old._sample(c, 0)]
        with ThreadPoolExecutor(4) as ex:
            a = list(ex.map(lambda q: heard(q["audio"], q["sr"], kind, traits), A))
            b = list(ex.map(lambda y: heard(y, mel.SR, kind, traits), B))
        E = np.array([[np.nan if q is None else np.abs((q - w[k]) / sd).mean() for q in (x, y)] for x, y, w in zip(a, b, want)])
        both = np.isfinite(E).all(1)
        # A recording, not a tape, is one row, so tapes are averaged before comparing.
        tape = d.drop_duplicates("record_id").set_index("record_id").session.reindex(ids).to_numpy()
        M = pd.DataFrame(E[both], columns=["new", "old"]).groupby(tape[both]).mean()
        out[kind] = {"recordings": len(ids), "call_found": {"new": float(np.isfinite(E[:, 0]).mean()), "old": float(np.isfinite(E[:, 1]).mean())},
                     "compared": int(both.sum()), "tapes": len(M), "error": {"new": float(np.nanmean(E[:, 0])), "old": float(np.nanmean(E[:, 1]))},
                     "error_same_recordings": M.mean().to_dict(), "new_minus_old": paired(M.new, M.old) if len(M) > 2 else None}  # fmt: skip
    (R / "results/v3/generator.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
