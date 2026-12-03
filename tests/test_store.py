from hypothesis import given
from hypothesis import strategies as st

from pinserve import Database, FeatureRow
from pinserve.store import FeatureStore


def make():
    return FeatureStore(Database(":memory:"))


def row(value, event_ts, ingest_ts, entity="e", feature="f"):
    return FeatureRow(entity, feature, value, event_ts, ingest_ts)


def test_as_of_ignores_values_from_the_future():
    store = make()
    store.append([row(1, 100, 100), row(2, 200, 200)])
    assert store.get_asof("e", "f", as_of=150, known_at=10_000).value == 1
    assert store.get_asof("e", "f", as_of=200, known_at=10_000).value == 2  # boundary is inclusive
    assert store.get_asof("e", "f", as_of=99, known_at=10_000) is None


def test_known_at_hides_late_arriving_data():
    store = make()
    # event at t=100 but only ingested at t=900: a request served at t=500 could not have seen it
    store.append([row(1, 50, 50), row(2, 100, 900)])
    assert store.get_asof("e", "f", as_of=500, known_at=500).value == 1
    assert store.get_asof("e", "f", as_of=500, known_at=900).value == 2


def test_later_correction_wins_at_the_same_event_time():
    store = make()
    store.append([row(1, 100, 100), row(2, 100, 300)])
    assert store.get_asof("e", "f", 100, known_at=200).value == 1
    assert store.get_asof("e", "f", 100, known_at=300).value == 2


def test_full_ties_are_broken_by_insertion_order():
    store = make()
    store.append([row(1, 100, 100), row(2, 100, 100)])
    assert store.get_asof("e", "f", 100, 100).value == 2


def test_entities_and_features_do_not_leak_into_each_other():
    store = make()
    store.append([row(1, 1, 1, "a", "x"), row(2, 1, 1, "b", "x"), row(3, 1, 1, "a", "y")])
    assert store.get_asof("a", "x", 5, 5).value == 1
    assert store.get_asof("b", "x", 5, 5).value == 2
    assert store.get_asof("a", "y", 5, 5).value == 3


def test_rejects_non_integer_values():
    import pytest

    with pytest.raises(TypeError):
        make().append([FeatureRow("e", "f", 1.5, 1, 1)])


ts = st.integers(min_value=0, max_value=30)
rows_st = st.lists(
    st.builds(FeatureRow, st.just("e"), st.just("f"), st.integers(-5, 5), ts, ts), max_size=12
)


@given(rows=rows_st, as_of=ts, known_at=ts)
def test_sql_lookup_matches_a_plain_python_reference(rows, as_of, known_at):
    """Differential test: the SQL query against an obviously-correct reimplementation."""
    store = make()
    store.append(rows)
    visible = [
        (r.event_ts, r.ingest_ts, seq, r.value)
        for seq, r in enumerate(rows)
        if r.event_ts <= as_of and r.ingest_ts <= known_at
    ]
    expected = max(visible)[3] if visible else None
    got = store.get_asof("e", "f", as_of, known_at)
    assert (None if got is None else got.value) == expected
