import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from scripts.add_recordings import add


def _csv(tmp_path, **change):
    rng = np.random.default_rng(1)
    sf.write(tmp_path / "a.wav", 0.1 * rng.standard_normal(8000).astype(np.float32), 16000)
    row = {"file": "a.wav", "species": "Orcinus orca", "session": "day1", **change}
    pd.DataFrame([row]).to_csv(tmp_path / "r.csv", index=False)
    return tmp_path / "r.csv"


def test_added_recording_is_stored_once_with_gaps_kept(tmp_path):
    from ancestral.config import RAW

    csv = _csv(tmp_path)
    add(csv)
    d = add(csv)
    assert len(d) == 1 and (RAW / f"{d.record_id[0]}.wav").exists()
    assert d.session[0] == "u-day1" and pd.isna(d.date[0]) and pd.isna(d.call_type[0])


@pytest.mark.parametrize("change,message", [({"species": "Moby dick"}, "not in the tree"), ({"file": "b.wav"}, "cannot read"), ({"call_type": "song"}, "call_type"), ({"session": None}, "session is empty")])
def test_bad_rows_are_explained(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        add(_csv(tmp_path, **change))
