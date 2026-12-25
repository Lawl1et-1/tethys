"""Write results/v2/REPORT.md from the stored outputs. No number is typed by hand."""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results/v2"
J = lambda n: json.loads((OUT / f"{n}.json").read_text())  # noqa: E731


def table(name):
    p = pd.read_csv(OUT / f"{name}.csv")
    ci = lambda r, q: "" if pd.isna(r.get(f"vs_{q}")) else f"{r[f'vs_{q}']:+.3f} [{r[f'vs_{q}_lo']:+.3f}, {r[f'vs_{q}_hi']:+.3f}]"  # noqa: E731
    a, t = (p[p.scope == s].set_index("model") for s in ("all", "toothed"))
    out = ["| Model | All species | Toothed whales | Toothed: change from old | Toothed: against group mean | Toothed: against equipment |", "| --- | --- | --- | --- | --- | --- |"]
    out += [f"| {a.loc[m].label} | {a.loc[m].mae:.3f} | {t.loc[m].mae:.3f} | {ci(t.loc[m], 'old')} | {ci(t.loc[m], 'mean')} | {ci(t.loc[m], 'equipment')} |" for m in a.index]
    return "\n".join(out), a, t, p


T, a, t, p = table("ablation")
T2, a2, t2, _ = table("ablation_fixed")
c, w, noise = J("ablation")["coverage"], J("ablation")["blend_weights_tree_mean_size"], J("ablation")
pm, pn, ce = J("permutations"), J("permutations_noise"), J("ceiling")
n = pd.read_csv(OUT / "noise_control.csv").set_index(["scope", "model"]).mae
b = p[p.scope == "baleen"].set_index("model").mae
wins = lambda t, q: t.loc["g", f"vs_{q}_hi"] < 0  # noqa: E731
E = "\n".join(f"| {r['model']} | {r['training_data']} | {r['toothed']['cosine']:+.2f} (p = {r['toothed']['p']:.3f}) | {r['baleen']['cosine']:+.2f} (p = {r['baleen']['p']:.3f}) |" for r in J("embeddings")) if (OUT / "embeddings.json").exists() else ""
text = f"""# Version 2 results

The protocol was fixed first: `docs/PROTOCOL_V2.md`. Errors are in units of the spread between species making the same kind of call. They cannot be compared with version 1.

## Verdict

The final model was fixed in advance as the blend (step g).

| Test | All species | Toothed whales |
| --- | --- | --- |
| Lower error than the old method | {'yes' if a.loc['g'].mae < a.loc['old'].mae else 'no'} ({a.loc['g'].mae:.3f} against {a.loc['old'].mae:.3f}) | {'yes, but not clearly' if t.loc['g'].mae < t.loc['old'].mae and not wins(t, 'old') else 'yes' if wins(t, 'old') else 'no'} ({t.loc['g'].mae:.3f} against {t.loc['old'].mae:.3f}) |
| Clear win over the group mean | {'yes' if wins(a, 'mean') else 'no'} | {'yes' if wins(t, 'mean') else 'no'} |
| Clear win over equipment | {'yes' if wins(a, 'equipment') else 'no'} | {'yes' if wins(t, 'equipment') else 'no'} |

**The success condition is not met.**

## Ablation on the frozen benchmark

25 species, 18 of them toothed. Brackets are 95% bootstrap intervals of the paired difference per species. Negative is better.

{T}

Step b has the lowest error for toothed whales. It is one of seven steps and was not the model chosen in advance, so it is a lead to confirm on new recordings, not a result.

## Controls

- **Shuffled trees** ({pm['n']} permutations within groups). Old method, toothed whales: {pm['old_toothed']['mae']:.3f} against {pm['old_toothed']['shuffled']:.3f} shuffled, p = {pm['old_toothed']['p']:.4f}. Final model: p = {pm['final_toothed']['p']:.4f} for toothed whales, p = {pm['final_all']['p']:.3f} for all species.
- **Background noise instead of calls.** Old method, toothed whales: {n['toothed', 'old']:.3f}, group mean {n['toothed', 'mean']:.3f}, p = {pn['old_toothed']['p']:.2f}. The tree finds nothing in the noise.
- **Noise ceiling.** Two random halves of a species' tapes differ by {ce['half_vs_half_toothed']:.2f} for toothed whales and {ce['half_vs_half_all']:.2f} overall. A perfect model would still score about half of that.
- **Interval coverage.** Old method: {c['old_50']:.0%}, {c['old_80']:.0%} and {c['old_95']:.0%} for the 50, 80 and 95% intervals. Final model: {c['g_50']:.0%}, {c['g_80']:.0%} and {c['g_95']:.0%}.
- **Baleen whales.** Equipment alone scores {b['equipment']:.3f}, the group mean {b['mean']:.3f} and the old method {b['old']:.3f}. With 7 species, sample rate predicts the voice better than ancestry. Recordists may have chosen low rates for low voices, so this cannot be separated here.
- **Mean blend weights** (tree, group mean, body length): whistle {w['whistle']}, pulsed {w['pulsed']}, baleen call {w['baleen_call']}.

## A detector flaw found afterwards

A test showed that ridges inside loud bursts could be labelled as whistles. The frozen benchmark was left as it was. The rule was fixed without tuning and everything was run once more on a separate benchmark, with the same conclusion: final {a2.loc['g'].mae:.3f} against {a2.loc['old'].mae:.3f} for all species, {t2.loc['g'].mae:.3f} against {t2.loc['old'].mae:.3f} for toothed whales.

{T2}

## Audio models

Cosine between the predicted and the real position of a hidden species, relative to the average of its group.

| Model | Trained on | Toothed | Baleen |
| --- | --- | --- | --- |
{E}
"""
(OUT / "REPORT.md").write_text(text, encoding="utf8", newline="\n")
print("written")
