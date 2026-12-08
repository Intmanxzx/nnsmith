import pytest
import torch

from nnsmith.stateful import StatefulGraph, Value, ValueType
from nnsmith.stateful_torch import materialize, materialize_fx


@pytest.mark.parametrize(
    "dtype,overload,values,expected",
    [
        ("int", "int", [3, 1, 2], [1, 2, 3]),
        ("float", "float", [3.5, 1.5, 2.5], [1.5, 2.5, 3.5]),
        ("bool", "bool", [True, False, True], [False, True, True]),
    ],
)
def test_scalar_list_mutation_is_observed_by_graph_output(
    dtype, overload, values, expected
):
    g = StatefulGraph()
    scalar = ValueType("scalar", dtype)
    for i in range(3):
        g.add_input("x" + str(i), scalar)
    g.append(
        "prim.ListConstruct",
        tuple(g.inputs),
        (Value("xs", ValueType("list", elements=(scalar,) * 3), ("list",), "list"),),
    )
    g.append(
        "aten.sort." + overload,
        ("xs",),
        (),
        attributes={"bindings": {"self": {"input": 0}, "reverse": {"literal": False}}},
        writes=("list",),
    )
    fn = materialize(g, ("xs",))
    assert fn(*values) == (expected,)
    assert fn(*values) == (expected,)
    fx = materialize_fx(g, ("xs",))
    assert fx(*values) == (expected,)
    assert torch.compile(fx, backend="eager", fullgraph=True)(*values) == (expected,)


def test_tensor_list_sort_preserves_tensor_identity():
    g = StatefulGraph()
    tensor = ValueType("tensor", "int64", ())
    for i in range(3):
        g.add_input("x" + str(i), tensor, ("s" + str(i),))
    g.append(
        "prim.ListConstruct",
        tuple(g.inputs),
        (
            Value(
                "xs",
                ValueType("list", elements=(tensor,) * 3),
                ("list", "s0", "s1", "s2"),
                "list",
            ),
        ),
    )
    g.append(
        "aten.sort.Tensor",
        ("xs",),
        (),
        attributes={"bindings": {"self": {"input": 0}}},
        writes=("list",),
    )
    xs = [torch.tensor(i) for i in (3, 1, 2)]
    result = materialize(g, ("xs",))(*xs)[0]
    assert [x.item() for x in result] == [1, 2, 3]
    assert [x.data_ptr() for x in result] == [xs[i].data_ptr() for i in (1, 2, 0)]
    fx_result = materialize_fx(g, ("xs",))(*xs)[0]
    assert [x.data_ptr() for x in fx_result] == [xs[i].data_ptr() for i in (1, 2, 0)]


@pytest.mark.parametrize(
    "target,arity,extra",
    [
        ("aten._native_batch_norm_legit.default", 3, {"training": True}),
        ("aten._batch_norm_with_update.default", 4, {}),
    ],
)
def test_batch_norm_running_state_matches_native(target, arity, extra):
    g = StatefulGraph()
    t = ValueType("tensor", "float32")
    for name in ("x", "mean", "variance", "weight", "bias"):
        g.add_input(name, t, (name,))
    bindings = {
        "input": {"input": 0},
        "running_mean": {"input": 1},
        "running_var": {"input": 2},
        "weight": {"input": 3},
        "bias": {"input": 4},
        "momentum": {"literal": 0.1},
        "eps": {"literal": 1e-5},
    }
    bindings.update({k: {"literal": v} for k, v in extra.items()})
    g.append(
        target,
        ("x", "mean", "variance", "weight", "bias"),
        tuple(Value("y" + str(i), t, ("result" + str(i),)) for i in range(arity)),
        attributes={"bindings": bindings},
        writes=("mean", "variance"),
    )
    fn = materialize(g, ("y0", "mean", "variance"))
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    mean, variance = torch.zeros(3), torch.ones(3)
    expected_mean, expected_var = mean.clone(), variance.clone()
    op = getattr(getattr(torch.ops.aten, target.split(".")[1]), "default")
    expected = op(
        x,
        torch.ones(3),
        torch.zeros(3),
        expected_mean,
        expected_var,
        **extra,
        momentum=0.1,
        eps=1e-5
    )
    actual = fn(x, mean, variance, torch.ones(3), torch.zeros(3))
    for a, b in zip(actual, (expected[0], expected_mean, expected_var)):
        torch.testing.assert_close(a, b)
    assert actual[1].data_ptr() == mean.data_ptr()
    fx = materialize_fx(g, ("y0", "mean", "variance"))
    compiled = torch.compile(fx, backend="eager", fullgraph=True)
    actual = compiled(x, torch.zeros(3), torch.ones(3), torch.ones(3), torch.zeros(3))
    for a, b in zip(actual, (expected[0], expected_mean, expected_var)):
        torch.testing.assert_close(a, b)


def test_missing_mutation_dependency_is_rejected():
    g = StatefulGraph()
    scalar = ValueType("scalar", "int")
    g.add_input("xs", ValueType("list", elements=(scalar,)), ("list",))
    g.append(
        "aten.sort.int", ("xs",), (), attributes={"bindings": {"self": {"input": 0}}}
    )
    with pytest.raises(ValueError, match="container alias"):
        materialize(g, ("xs",))


def _runtime_length_graph(binding):
    g = StatefulGraph()
    t = ValueType("tensor", "float32", (4, 3))
    g.add_input("x", t, ("storage",))
    g.append(
        "aten.narrow.default",
        ("x",),
        (Value("y", t, ("storage",)),),
        attributes={
            "bindings": {
                "self": {"input": 0},
                "dim": {"literal": 0},
                "start": {"literal": 0},
                "length": binding,
            }
        },
    )
    return g


@pytest.mark.parametrize("lower", [materialize, materialize_fx])
def test_runtime_extent_roundtrip_reads_current_tensor_and_preserves_view(lower):
    import json

    g = _runtime_length_graph({"size_of": 0, "axis": 0})
    rebuilt = StatefulGraph.from_dict(json.loads(json.dumps(g.to_dict())))
    fn = lower(rebuilt, ("y",))
    for rows in (2, 7):
        x = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
        (y,) = fn(x)
        torch.testing.assert_close(y, x)
        assert y.untyped_storage()._cdata == x.untyped_storage()._cdata


@pytest.mark.parametrize(
    "binding",
    [
        {"size_of": 1, "axis": 0},
        {"size_of": False, "axis": 0},
        {"size_of": 0, "axis": 2},
        {"size_of": 0, "axis": True},
    ],
)
def test_invalid_runtime_extent_is_rejected_before_execution(binding):
    with pytest.raises(ValueError, match="invalid"):
        materialize_fx(_runtime_length_graph(binding), ("y",))


@pytest.mark.parametrize("lower", [materialize, materialize_fx])
def test_factory_shape_binding_survives_json_and_reads_runtime_tensor(lower):
    import json

    g = StatefulGraph()
    tensor = ValueType("tensor", "float32", (2, 3))
    g.add_input("carrier", tensor, ("input",))
    g.append(
        "aten.zeros.default",
        ("carrier",),
        (Value("y", tensor, ("output",)),),
        attributes={"bindings": {"size": {"shape_of": 0}, "dtype": {"literal": 6}}},
    )
    fn = lower(StatefulGraph.from_dict(json.loads(json.dumps(g.to_dict()))), ("y",))
    for shape in ((2, 3), (7, 4)):
        carrier = torch.ones(shape)
        (y,) = fn(carrier)
        torch.testing.assert_close(y, torch.zeros_like(carrier))
        assert y.untyped_storage()._cdata != carrier.untyped_storage()._cdata


@pytest.mark.parametrize("lower", [materialize, materialize_fx])
@pytest.mark.parametrize("step", [-2, 0.5, -0.5])
def test_affine_extent_drives_arange_after_serialization(lower, step):
    import json

    g = StatefulGraph()
    t = ValueType("tensor", "float32", (4,))
    g.add_input("x", t, ("carrier",))
    g.append(
        "aten.arange.start_step",
        ("x",),
        (Value("y", t, ("result",)),),
        attributes={
            "bindings": {
                "start": {"literal": 2},
                "step": {"literal": step},
                "dtype": {"literal": 6},
                "end": {"size_of": 0, "axis": 0, "scale": step, "offset": 2},
            }
        },
    )
    fn = lower(StatefulGraph.from_dict(json.loads(json.dumps(g.to_dict()))), ("y",))
    for n in (3, 7):
        (y,) = fn(torch.zeros(n))
        torch.testing.assert_close(
            y, torch.arange(2, 2 + n * step, step, dtype=torch.float32)
        )


@pytest.mark.parametrize("lower", [materialize, materialize_fx])
def test_serialized_runtime_extent_predicate_changes_sort_direction(lower):
    import json

    g = StatefulGraph()
    scalar = ValueType("scalar", "int")
    g.add_input("xs", ValueType("list", elements=(scalar,) * 3), ("list",))
    # Declare the mutable input's container identity separately from storage.
    g.values["xs"] = Value("xs", g.values["xs"].type, ("list",), "list")
    g.add_input("x", ValueType("tensor", "uint8", (3,)), ("x_storage",))
    g.append(
        "aten.sort.int",
        ("xs", "x"),
        (),
        attributes={
            "bindings": {
                "self": {"input": 0},
                "reverse": {"size_of": 1, "axis": 0, "greater_than": 3},
            }
        },
        writes=("list",),
    )
    fn = lower(StatefulGraph.from_dict(json.loads(json.dumps(g.to_dict()))), ("xs",))
    for n in (2, 3, 4):
        original = [4, 9, 1]
        (result,) = fn(original, torch.zeros(n, dtype=torch.uint8))
        assert result == ([9, 4, 1] if n > 3 else [1, 4, 9])
        if lower is materialize_fx:
            assert result is original
