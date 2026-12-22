import pandas as pd
import pytest

from ml.datasets.make_splits import attach_split, event_to_split


def test_event_in_two_splits_is_rejected():
    with pytest.raises(ValueError):
        event_to_split({"train": ["a", "b"], "val": ["b"], "test": ["c"]})


def test_attach_split_keeps_whole_events_and_drops_unassigned():
    df = pd.DataFrame({"event": ["a", "a", "b", "c", "d"], "x": range(5)})
    out = attach_split(df, {"train": ["a"], "val": ["b"], "test": ["c"]})
    assert set(out["event"]) == {"a", "b", "c"}
    assert (out.groupby("event")["split"].nunique() == 1).all()
