"""Typed graph values and effect ordering for stateful operator dialects.

This opt-in IR leaves GraphIR and historical symbolic generation unchanged.
Alias groups describe storage/container identity; versions describe observable
updates. An operation which returns nothing can still advance an alias group.
"""
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class ValueType:
    kind: str
    dtype: Optional[str] = None
    shape: Tuple[Any, ...] = ()
    elements: Tuple["ValueType", ...] = ()
    layout: str = "strided"
    element_type: Optional["ValueType"] = None

    def __post_init__(self):
        if self.kind not in {"tensor", "scalar", "list", "tuple", "none"}:
            raise ValueError("unknown graph value kind")
        if self.kind in {"tensor", "scalar"} and not self.dtype:
            raise ValueError("numeric values require a dtype")
        if self.kind != "tensor" and self.shape:
            raise ValueError("only tensors have dimensions")
        if self.kind not in {"list", "tuple"} and self.elements:
            raise ValueError("only containers have element types")
        if self.element_type is not None and self.kind != "list":
            raise ValueError("only lists have a declared element type")


@dataclass(frozen=True)
class Value:
    name: str
    type: ValueType
    # Includes transitive tensor storage aliases for a list of tensor views.
    aliases: Tuple[str, ...] = ()
    # A mutable list owns its container identity separately from tensor storage.
    container_alias: Optional[str] = None


@dataclass(frozen=True)
class Effect:
    alias: str
    before: int
    after: int


@dataclass(frozen=True)
class Node:
    target: str
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    attributes: Dict[str, Any]
    dependencies: Tuple[int, ...]
    effects: Tuple[Effect, ...]


@dataclass
class StatefulGraph:
    values: Dict[str, Value] = field(default_factory=dict)
    nodes: list = field(default_factory=list)
    inputs: list = field(default_factory=list)
    _producer: dict = field(default_factory=dict, repr=False)
    _last_write: dict = field(default_factory=dict, repr=False)
    _readers: dict = field(default_factory=dict, repr=False)
    _versions: dict = field(default_factory=dict, repr=False)

    def add_input(self, name, value_type, aliases=()):
        self._add_value(Value(name, value_type, tuple(aliases)))
        self.inputs.append(name)
        return self.values[name]

    def _add_value(self, value):
        if not value.name or value.name in self.values:
            raise ValueError("duplicate or empty graph value name")
        self._validate_value(value)
        self.values[value.name] = value
        for alias in value.aliases:
            self._versions.setdefault(alias, 0)

    @staticmethod
    def _validate_value(value):
        if len(set(value.aliases)) != len(value.aliases) or any(
            not a for a in value.aliases
        ):
            raise ValueError("invalid alias identities")
        if value.container_alias is not None and (
            value.type.kind != "list" or value.container_alias not in value.aliases
        ):
            raise ValueError("invalid container alias")

    def append(self, target, inputs, outputs, *, attributes=None, writes=()):
        """Append with RAW, WAR and WAW dependencies, including aliased reads.

        outputs are Values; writes are alias identities, not value names.
        All validation precedes mutation so a failed insertion is atomic.
        """
        inputs, outputs, writes = tuple(inputs), tuple(outputs), tuple(writes)
        if any(name not in self.values for name in inputs):
            raise ValueError("undefined input")
        names = [value.name for value in outputs]
        if any(not name or name in self.values for name in names) or len(
            set(names)
        ) != len(names):
            raise ValueError("duplicate or empty output")
        for value in outputs:
            self._validate_value(value)
        aliases = {alias for name in inputs for alias in self.values[name].aliases}
        if not set(writes) <= aliases or len(writes) != len(set(writes)):
            raise ValueError("writes must identify distinct input aliases")
        deps = {self._producer[name] for name in inputs if name in self._producer}
        for alias in aliases:
            if alias in self._last_write:
                deps.add(self._last_write[alias])
        for alias in writes:
            deps.update(self._readers.get(alias, ()))
        effects = tuple(
            Effect(alias, self._versions[alias], self._versions[alias] + 1)
            for alias in writes
        )
        node = Node(
            target,
            inputs,
            tuple(names),
            dict(attributes or {}),
            tuple(sorted(deps)),
            effects,
        )
        index = len(self.nodes)
        for value in outputs:
            self._add_value(value)
            self._producer[value.name] = index
        for alias in aliases - set(writes):
            self._readers.setdefault(alias, set()).add(index)
        for effect in effects:
            self._versions[effect.alias] = effect.after
            self._last_write[effect.alias] = index
            self._readers[effect.alias] = set()
        self.nodes.append(node)
        return node

    def observable_effects(self):
        return tuple(
            sorted(
                (alias, version) for alias, version in self._versions.items() if version
            )
        )

    def extend(self, fragment, prefix, bindings=None):
        """Compose a typed fragment, recomputing all cross-fragment effects.

        bindings maps fragment inputs to existing values. Exact value types
        are necessary but not sufficient for numerical domain legality; the
        dialect must still enforce its operation-specific preconditions.
        Build on a copy so rejected insertion cannot partially mutate self.
        """
        import copy

        if not isinstance(prefix, str) or not prefix:
            raise ValueError("nonempty fragment prefix required")
        bindings = dict(bindings or {})
        if set(bindings) - set(fragment.inputs):
            raise ValueError("only fragment inputs can be bound")
        pending = copy.deepcopy(self)
        names, aliases = {}, {}
        for source, destination in bindings.items():
            if destination not in pending.values:
                raise ValueError("undefined composition binding")
            a, b = fragment.values[source], pending.values[destination]
            if a.type != b.type:
                raise ValueError("composition type mismatch")
            if len(a.aliases) != len(b.aliases):
                raise ValueError("composition alias topology mismatch")
            if (a.container_alias is None) != (b.container_alias is None):
                raise ValueError("composition container topology mismatch")
            for old, new in zip(a.aliases, b.aliases):
                if old in aliases and aliases[old] != new:
                    raise ValueError("conflicting shared-storage binding")
                aliases[old] = new
            names[source] = destination
        for value in fragment.values.values():
            for alias in value.aliases:
                aliases.setdefault(alias, prefix + alias)
            names.setdefault(value.name, prefix + value.name)

        def renamed(value):
            return Value(
                names[value.name],
                value.type,
                tuple(aliases[a] for a in value.aliases),
                aliases[value.container_alias] if value.container_alias else None,
            )

        for name in fragment.inputs:
            if name not in bindings:
                pending._add_value(renamed(fragment.values[name]))
                pending.inputs.append(names[name])
        for node in fragment.nodes:
            pending.append(
                node.target,
                tuple(names[n] for n in node.inputs),
                tuple(renamed(fragment.values[n]) for n in node.outputs),
                attributes=copy.deepcopy(node.attributes),
                writes=tuple(aliases[e.alias] for e in node.effects),
            )
        self.__dict__.update(pending.__dict__)
        return names

    def to_dict(self):
        return {
            "version": 1,
            "inputs": list(self.inputs),
            "values": [asdict(value) for value in self.values.values()],
            "nodes": [asdict(node) for node in self.nodes],
        }

    @classmethod
    def from_dict(cls, data):
        """Rebuild dependencies; never trust serialized effects or ordering."""
        if (
            set(data) != {"version", "inputs", "values", "nodes"}
            or data["version"] != 1
        ):
            raise ValueError("unsupported stateful graph encoding")

        def parse_type(raw):
            return ValueType(
                raw["kind"],
                raw["dtype"],
                tuple(raw["shape"]),
                tuple(parse_type(t) for t in raw["elements"]),
                raw["layout"],
                parse_type(raw["element_type"]) if raw.get("element_type") else None,
            )

        values = {}
        for raw in data["values"]:
            value = Value(
                raw["name"],
                parse_type(raw["type"]),
                tuple(raw["aliases"]),
                raw["container_alias"],
            )
            if value.name in values:
                raise ValueError("duplicate encoded value")
            values[value.name] = value
        graph = cls()
        for name in data["inputs"]:
            graph._add_value(values[name])
            graph.inputs.append(name)
        for raw in data["nodes"]:
            node = graph.append(
                raw["target"],
                raw["inputs"],
                [values[name] for name in raw["outputs"]],
                attributes=raw["attributes"],
                writes=[effect["alias"] for effect in raw["effects"]],
            )
            if node.dependencies != tuple(raw["dependencies"]) or [
                asdict(e) for e in node.effects
            ] != list(raw["effects"]):
                raise ValueError("serialized state dependencies differ from graph")
        if set(values) != set(graph.values):
            raise ValueError("unbound encoded graph values")
        return graph
