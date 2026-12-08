import copy

import pytest

from nnsmith.stateful import StatefulGraph, Value, ValueType


def fragment():
    graph = StatefulGraph()
    typ = ValueType("tensor", "float32", (2, 3))
    graph.add_input("x", typ, ("s",))
    graph.append(
        "aten.alias.default",
        ("x",),
        (Value("y", typ, ("s",)),),
        attributes={"bindings": {"self": {"input": 0}}},
    )
    return graph


def test_composition_links_outputs_and_aliases():
    graph = StatefulGraph()
    first = graph.extend(fragment(), "a_")
    second = graph.extend(fragment(), "b_", {"x": first["y"]})
    assert graph.inputs == ["a_x"]
    assert graph.nodes[1].inputs == ("a_y",)
    assert graph.nodes[1].dependencies == (0,)
    assert graph.values[second["y"]].aliases == ("a_s",)
    assert StatefulGraph.from_dict(graph.to_dict()).to_dict() == graph.to_dict()


def test_rejected_composition_is_atomic():
    graph = fragment()
    before = copy.deepcopy(graph.to_dict())
    with pytest.raises(ValueError):
        graph.extend(fragment(), "a_", {"x": "missing"})
    assert graph.to_dict() == before


def test_mutation_depends_on_prior_fragment_reader():
    graph = fragment()
    update = StatefulGraph()
    typ = graph.values["x"].type
    update.add_input("in", typ, ("u",))
    update.append("test.write", ("in",), (), writes=("u",))
    graph.extend(update, "b_", {"in": "y"})
    assert graph.nodes[1].dependencies == (0,)
    assert graph.observable_effects() == (("s", 1),)
