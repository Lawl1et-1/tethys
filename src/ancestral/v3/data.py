"""From single calls and published tables to units (tapes, days, studies) per call type."""
from __future__ import annotations

import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from ancestral.v3.calls import PULSED, WHISTLE
from ancestral.v3.models import MODERN, PUBLISHED, WATKINS, Units, World

ROOT = Path(__file__).resolve().parents[3]
TRAITS = {"whistle": list(WHISTLE), "pulsed": list(PULSED)}
CUT = {"max_hz": "cut_max", "range_hz": "cut_max", "start_hz": "cut_start", "end_hz": "cut_end", "peak_hz": "cut_max"}
CLICKERS = ("Phoco", "Neopho", "Cephalorhynchus", "Physeter", "Kogia")  # no whistles, clicks above or outside the band
MIN_PER_TAPE = 3
MIN_SAMPLE = 10
WINNER = ROOT / "results/v3/winner.json"


def to_log(v, trait):
    return np.log2(np.asarray(v, float) + (1.0 if trait == "inflections" else 0.0))


def natural(v, trait):
    return 2.0 ** np.asarray(v, float) - (1.0 if trait == "inflections" else 0.0)


def censored_mean(v, w, cut):
    """(log2 of the arithmetic mean, squared error, lower bound or nan) of one tape."""
    n = w.sum() ** 2 / (w**2).sum()
    m = (w * v).sum() / w.sum()
    if not cut.any():
        s = np.sqrt((w * (v - m) ** 2).sum() / w.sum())
        return m, (s / max(m, 1e-9) / np.log(2)) ** 2 / n, np.nan
    if cut.mean() > 0.5:
        return np.nan, np.nan, np.log2(m)
    y = np.log2(v)

    def nll(p):
        s = np.exp(p[1])
        z = (y - p[0]) / s
        return -(w * np.where(cut, norm.logsf(z), norm.logpdf(z) - p[1])).sum() + 0.5 * ((p[1] - np.log(0.4)) / 0.7) ** 2

    p = minimize(nll, [y.mean(), np.log(y.std() + 0.1)], method="Nelder-Mead").x
    s2 = np.exp(2 * p[1])
    seen = n * (1 - cut.mean())  # calls that ran out of band say less
    return 2 ** (p[0] + np.log(2) * s2 / 2), s2 / seen * (1 + np.log(2) ** 2 * s2 / 2), np.nan


def units(calls: pd.DataFrame, kind: str, noise: bool = False) -> pd.DataFrame:
    """One row per tape: a value, a squared error and maybe a bound for each trait."""
    d = calls[(calls.kind == ("noise" if noise else kind)) & ~calls.species.str.startswith(CLICKERS)]
    rows = []
    for (sp, tape), g in d.groupby(["species", "session"]):
        if len(g) < MIN_PER_TAPE:
            continue
        r = {"species": sp, "unit": tape, "n": len(g), "rate": np.log2(g.rate.median())}
        for t in TRAITS[kind]:
            v, w = g[t].to_numpy(float), g.w.to_numpy(float)
            cut = g[CUT[t]].fillna(False).to_numpy(bool) if t in CUT else np.zeros(len(g), bool)
            ok = np.isfinite(v)
            m, e, b = censored_mean(v[ok], w[ok], cut[ok]) if ok.sum() >= MIN_PER_TAPE else (np.nan,) * 3
            r[t] = to_log(m, t) if np.isfinite(m) else np.nan
            r[t + "_v"] = e * (m / (m + 1)) ** 2 if t == "inflections" and np.isfinite(e) else e
            r[t + "_b"] = b
        rows.append(r)
    return pd.DataFrame(rows)


def published(kind: str) -> pd.DataFrame:
    """One row per species and study. Several populations or call types in a study are averaged."""
    d = pd.read_csv(ROOT / "data/reference/published_calls.csv")
    d = d[d.n >= MIN_SAMPLE]  # rows without a sample size cannot be weighed
    d = d[(d.kind == kind) & ~d.species.str.startswith(CLICKERS)]
    rows = []
    for (sp, study), g in d.groupby(["species", "study"]):
        r = {"species": sp, "unit": study, "n": g.n.max(), "rate": np.nan}
        for t in TRAITS[kind]:
            q = g[g.trait == t]
            if not len(q):
                r[t] = r[t + "_v"] = r[t + "_b"] = np.nan
                continue
            m, n = np.average(q["mean"], weights=q.n), q.n.sum()
            sd = np.sqrt(np.average(q.sd**2, weights=q.n)) if q.sd.notna().all() else np.nan
            top = q.bandwidth_hz.min()
            short = t in ("max_hz", "range_hz") and np.isfinite(top) and top < _top(g, m if t == "max_hz" else np.nan)
            r[t] = np.nan if short else to_log(m, t)
            r[t + "_b"] = to_log(m, t) if short else np.nan
            r[t + "_v"] = (sd / (m + (t == "inflections")) / np.log(2)) ** 2 / n if np.isfinite(sd) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def _top(g: pd.DataFrame, _):
    q = g[g.trait == "max_hz"]
    return (q["mean"] + q.sd.fillna(0)).max() if len(q) else 0.0


def world() -> tuple[list[str], World]:
    from ancestral.phylogeny.tree import Phylogeny

    z = np.load(ROOT / "data/phylogeny/lloyd_slater_toothed.npz")
    names = [str(s) for s in z["species"]]
    tree = Phylogeny.from_json(ROOT / "data/phylogeny/cetacea.json")
    M = tree.shared_matrix([tree.tip_of[s] for s in names], [tree.tip_of[s] for s in names])
    known = pd.read_csv(ROOT / "data/reference/body_length_m.csv").set_index("species").length_m
    size = known.reindex(names).to_numpy(float).copy()
    has = np.isfinite(size)
    for i in np.flatnonzero(~has):  # no length in the source: take the closest relative that has one
        size[i] = np.exp(np.log(size[has][M[i, has] >= M[i, has].max() - 1e-6]).mean())
    return names, World(M - M.min(), z["shared"].astype(float), np.log2(size))


def pack(rows: list[tuple[pd.DataFrame, int]], names: list[str], traits: list[str]) -> Units:
    d = pd.concat([r.assign(src=s) for r, s in rows if len(r)], ignore_index=True)
    d = d[d.species.isin(names)].reset_index(drop=True)
    g = lambda suf: d[[t + suf for t in traits]].to_numpy(float)  # noqa: E731
    return Units(g(""), g("_b"), g("_v"), d.species.map({s: i for i, s in enumerate(names)}).to_numpy(int), d.src.to_numpy(int), d.rate.to_numpy(float))


def calls(part: str) -> pd.DataFrame:
    if part == "locked":
        import json

        if not WINNER.exists() or not json.loads(WINNER.read_text()).get("winner"):
            raise PermissionError("The locked tapes stay closed until a winner is committed.")
        if subprocess.run(["git", "status", "--porcelain", str(WINNER), "src/ancestral/v3"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
            raise PermissionError("Commit the winner and the code first.")
        out = json.loads((ROOT / "results/v3/locked_excluded.json").read_text())
        d = pd.read_parquet(ROOT / "data/locked/calls.parquet")
        return d[~d.session.isin(out["tapes"]) & ~d.record_id.isin(out["clips"])].reset_index(drop=True)
    return pd.read_parquet(ROOT / f"data/v3/calls_{part}.parquet")


def tapes(kind: str, noise: bool = False) -> pd.DataFrame:
    return units(pd.concat([calls("unlocked"), calls("extra")], ignore_index=True), kind, noise)


def unlocked(kind: str, noise: bool = False) -> dict[str, pd.DataFrame]:
    out = {"watkins": tapes(kind, noise), "modern": units(calls("modern"), kind, noise)}
    if not noise:
        out["published"] = published(kind)
    return out


SOURCES = {"watkins": WATKINS, "modern": MODERN, "published": PUBLISHED}


def repeatability(y: np.ndarray, sp: np.ndarray) -> float:
    """Share of the variance between species for a single tape, by REML."""
    ok = np.isfinite(y)
    y, sp = y[ok], sp[ok]
    keep = np.isin(sp, [s for s in np.unique(sp) if (sp == s).sum() >= 2])
    y, sp = y[keep], sp[keep]
    if len(np.unique(sp)) < 3:
        return np.nan
    G = (sp[:, None] == sp[None]).astype(float)
    best = (-np.inf, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for r in np.linspace(0, 0.99, 100):
            K = r * G + (1 - r) * np.eye(len(y))
            Ki = np.linalg.inv(K)
            a = Ki.sum()
            e = y - (Ki @ y).sum() / a
            n = len(y) - 1
            ll = -0.5 * (n * np.log(e @ Ki @ e / n) + np.linalg.slogdet(K)[1] + np.log(a))
            if ll > best[0]:
                best = (ll, r)
    return best[1]
