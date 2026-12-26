"""Where does generation time go? Old and new generator, one request of 32 draws. -> results/v3/speed.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
T0 = time.perf_counter()
import torch  # noqa: E402

from ancestral.generation import mel  # noqa: E402
from ancestral.generation.speak import Speaker, generate, heard  # noqa: E402
from ancestral.generation.tracks import COND  # noqa: E402

t_import = time.perf_counter() - T0


def clock(f):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    r = f()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return r, round(time.perf_counter() - t, 3)


if __name__ == "__main__":
    out = {"imports": round(t_import, 2)}
    s, out["load_new"] = clock(Speaker)
    setup = json.loads((R / "results/v3/setup.json").read_text())
    for kind in COND:
        m = s.meta[kind]["c_mean"].numpy().astype(float)
        want = np.repeat(m[None], 32, 0)
        traits = setup[kind]["traits"]
        o = {}
        _, o["first_request_total"] = clock(lambda: generate(s, kind, traits, m[: len(traits)] if kind == "pulsed" else m[:5], np.ones(len(traits)), {}, seed=1))
        _, o["sampling_32"] = clock(lambda: s.tracks(kind, want, 0))
        Q, o["sampling_and_sound_32"] = clock(lambda: s.draw(kind, want, 0))
        _, o["measure_one"] = clock(lambda: heard(Q[0], kind, traits))
        for n in (2,):
            _, o["total"] = clock(lambda: generate(s, kind, traits, m[: len(traits)] if kind == "pulsed" else m[:5], np.ones(len(traits)), {}, seed=n))
        out[kind] = o
    from ancestral.config import load_config
    from ancestral.generation.voice import VoiceModel

    cfg = load_config()["features"]
    v, load = clock(VoiceModel)
    c = torch.from_numpy(np.zeros((32, v.meta["cond"]), np.float32))
    img, sampling = clock(lambda: v._sample(c, 0))
    k = v.meta
    _, total = clock(lambda: v.generate(k["s_mean"].numpy().astype(float), np.ones(11), np.zeros(64), k["e_mean"].numpy(), cfg, seed=0))
    _, voc = clock(lambda: mel.to_audio(img[0], iterations=40))
    out["old"] = {"load": load, "sampling_32": sampling, "vocoder_one": voc, "total": total}
    (R / "results/v3/speed.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
