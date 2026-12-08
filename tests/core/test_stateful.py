import pytest

from nnsmith.stateful import StatefulGraph, Value, ValueType


def test_view_write_orders_prior_and_future_reads_of_shared_storage():
    graph = StatefulGraph()
    t = ValueType("tensor", "float32", (4,))
    graph.add_input("base", t, ("storage",))
    graph.append("view", ("base",), (Value("view", t, ("storage",)),))
    graph.append("read", ("base",), (Value("before", t, ("copy",)),))
    write = graph.append("update", ("view",), (), writes=("storage",))
    after = graph.append("read", ("base",), (Value("after", t, ("new",)),))
    assert write.dependencies == (0, 1)
    assert after.dependencies == (2,)
    assert graph.observable_effects() == (("storage", 1),)


def test_no_return_list_sort_is_kept_and_sequenced_with_consumers():
    graph = StatefulGraph()
    scalar = ValueType("scalar", "int")
    graph.add_input("values", ValueType("list", elements=(scalar, scalar)), ("list",))
    sort = graph.append("aten.sort.int", ("values",), (), writes=("list",))
    read = graph.append("aten.sum.int", ("values",), (Value("sum", scalar),))
    second = graph.append("aten.sort.int", ("values",), (), writes=("list",))
    assert sort.outputs == () and read.dependencies == (0,)
    assert second.dependencies == (0, 1)
    assert graph.observable_effects() == (("list", 2),)


def test_failed_insertion_does_not_change_graph():
    graph = StatefulGraph()
    t = ValueType("tensor", "float32", (2,))
    graph.add_input("x", t, ("x",))
    with pytest.raises(ValueError, match="writes"):
        graph.append("bad", ("x",), (Value("out", t),), writes=("unknown",))
    assert list(graph.values) == ["x"] and not graph.nodes


def test_independent_storage_does_not_acquire_false_effect_dependency():
    graph = StatefulGraph()
    t = ValueType("tensor", "float32", (2,))
    graph.add_input("a", t, ("a",))
    graph.add_input("b", t, ("b",))
    graph.append("update", ("a",), (), writes=("a",))
    assert graph.append("read", ("b",), (Value("result", t),)).dependencies == ()


def test_json_round_trip_recomputes_effects_and_rejects_tampering():
    import json

    graph = StatefulGraph()
    t = ValueType("tensor", "float32", (2,))
    graph.add_input("x", t, ("storage",))
    graph.append("update", ("x",), (), writes=("storage",))
    graph.append("read", ("x",), (Value("result", t),))
    data = json.loads(json.dumps(graph.to_dict()))
    restored = StatefulGraph.from_dict(data)
    assert restored.to_dict() == graph.to_dict()
    data["nodes"][1]["dependencies"] = []
    with pytest.raises(ValueError, match="dependencies"):
        StatefulGraph.from_dict(data)
