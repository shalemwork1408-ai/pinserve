import pytest

from pinserve import InvalidBundle
from pinserve.models import compile_model
from pinserve.transforms import Transform


def test_linear_is_exact_integer_arithmetic():
    model = compile_model(
        {"type": "linear", "weights": {"x": 3, "y": -2}, "bias": 10, "threshold": 0}
    )
    assert model.predict({"x": 4, "y": 11}).score == 10 + 12 - 22  # 0
    assert model.predict({"x": 4, "y": 11}).label == 1  # 0 >= 0
    assert model.predict({"x": 4, "y": 12}).label == 0  # -2 < 0


def test_no_threshold_means_no_label():
    assert compile_model({"type": "linear", "weights": {"x": 1}}).predict({"x": 5}).label is None


def test_tree_ensemble_sends_equal_values_left():
    spec = {
        "type": "tree_ensemble",
        "trees": [
            {"feature": "x", "threshold": 4, "left": {"leaf": 1}, "right": {"leaf": 7}},
            {"leaf": 100},
        ],
    }
    model = compile_model(spec)
    assert model.predict({"x": 4}).score == 101  # 4 <= 4 goes left
    assert model.predict({"x": 5}).score == 107
    assert model.feature_names() == {"x"}


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "nope"},
        {"type": "linear", "weights": {}},
        {"type": "linear", "weights": {"x": 1.5}},
        {"type": "linear", "weights": {"x": True}},
        {"type": "linear", "weights": {"x": 1}, "bias": "3"},
        {"type": "tree_ensemble", "trees": []},
        {"type": "tree_ensemble", "trees": [{"feature": "x", "threshold": 1, "left": {"leaf": 1}}]},
    ],
)
def test_invalid_model_specs_are_rejected(spec):
    with pytest.raises(InvalidBundle):
        compile_model(spec)


def _t(*ops):
    return Transform({"outputs": [{"name": "o", "input": "i", "ops": list(ops)}]})


def test_scale_uses_floor_division_even_for_negatives():
    assert _t({"op": "scale", "num": 1, "den": 2}).apply({"i": -7}) == {"o": -4}
    assert _t({"op": "scale", "num": 3, "den": 2}).apply({"i": 5}) == {"o": 7}


def test_bucket_counts_edges_at_or_below_value():
    t = _t({"op": "bucket", "edges": [10, 20, 30]})
    assert [t.apply({"i": v})["o"] for v in (9, 10, 19, 20, 30, 99)] == [0, 1, 1, 2, 3, 3]


def test_ops_apply_in_order():
    assert _t({"op": "offset", "by": 5}, {"op": "clip", "lo": 0, "hi": 8}).apply({"i": 10}) == {
        "o": 8
    }
    assert _t({"op": "clip", "lo": 0, "hi": 8}, {"op": "offset", "by": 5}).apply({"i": 10}) == {
        "o": 13
    }


@pytest.mark.parametrize(
    "op",
    [
        {"op": "scale", "num": 1, "den": 0},
        {"op": "clip", "lo": 5, "hi": 1},
        {"op": "bucket", "edges": [3, 3]},
        {"op": "offset", "by": 1.0},
        {"op": "mystery"},
    ],
)
def test_invalid_ops_are_rejected(op):
    with pytest.raises(InvalidBundle):
        _t(op)
