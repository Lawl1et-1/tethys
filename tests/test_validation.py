import numpy as np
import pytest

from ancestral.ingestion.catalog import call_type, normalise, select
from ancestral.validation import holdout as H


@pytest.fixture(scope="module")
def ev(synthetic_dataset):
    from ancestral.dataset import Evidence

    return Evidence()


def test_hidden_species_and_its_tapes_leave_no_trace(ev, whale_tree):
    # Put another species on one of the hidden species' tapes.
    ev.rec = ev.rec.copy()
    orca = ev.rec.index[ev.rec.species == "Orcinus orca"]
    other = ev.rec.index[ev.rec.species == "Grampus griseus"]
    ev.rec.loc[other[:3], "session"] = ev.rec.session[orca[0]]
    r = H.predict_hidden(ev, whale_tree, "Orcinus orca", "pagel", "clap")
    assert "Orcinus orca" not in r["evidence"].species
    before = r["estimate"]["scalars"].mean.copy()
    # Corrupt everything recorded on the hidden tapes: the prediction must not move.
    tapes = set(ev.rec.session[orca])
    ev.S[ev.rec.session.isin(tapes).to_numpy()] = 999
    after = H.predict_hidden(ev, whale_tree, "Orcinus orca", "pagel", "clap")["estimate"]["scalars"].mean
    assert np.allclose(before, after)


def test_every_method_scores(synthetic_dataset, whale_tree):
    from ancestral.dataset import Evidence

    d = H.leave_one_out(Evidence(), whale_tree, "clap", only=None)
    assert set(d.method) == set(H.ALL_METHODS) and d.species.nunique() == 8
    assert d.mae.notna().all() and d[d.method == "pagel"].cover_80.between(0, 1).all()
    assert d[d.method == "global"].cosine.isna().all()  # undefined, not zero


def test_permutation_p_value_range(synthetic_dataset, whale_tree):
    from ancestral.dataset import Evidence

    r = H.permutation_test(Evidence(), whale_tree, "clap", n=5)
    assert 1 / 6 <= r["mae_p"] <= 1


@pytest.mark.parametrize("note,kind", [("Whistle", "tonal"), ("clicks, buzz", "pulsed"), ("Squeals; clicks.", "mixed"), ("Good cut", None), (None, None)])
def test_call_types_come_from_notes(note, kind):
    assert call_type(note) == kind


def _row(i, species="Orcinus orca", tape="61012", genus=1):
    return {"record_number": f"{tape}{i:03d}", "note": None, "observation_date": None, "location": {"name": [], "coordinates": []},
            "signal": {"class": None, "quality": None, "cut_size": 1.0, "source": []}, "sound": {"sample_rate": 40000},
            "animal": {"genus": [{"name": f"g{k}"} for k in range(genus)]}, "display_name": "X", "scientific_name": species,
            "_file": "f", "_row_group": 0, "_row": i, "_group_mb": 1.0}  # fmt: skip


def test_catalog_keeps_gaps_and_selection_balances():
    rows = [_row(i, tape=t) for t in ("61012", "62013", "63014") for i in range(30)] + [_row(99, "Physeter macrocephalus")] + [_row(98, genus=2)]
    c = normalise(rows)
    assert c.date.isna().all() and c.lat.isna().all()
    assert "Physeter catodon" in set(c.species)
    cfg = {"min_duration": 0.1, "max_duration": 9, "max_group_mb": 9, "seed": 0, "max_per_session": 12, "max_per_species": 30, "min_recordings": 5, "min_sessions": 2}
    s = select(c, {"Orcinus orca", "Physeter catodon"}, cfg)
    assert set(s.species) == {"Orcinus orca"} and len(s) == 30
    assert s.groupby("session").size().max() <= 12 and "61012098" not in set(s.record_id)
