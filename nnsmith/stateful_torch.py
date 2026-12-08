"""TorchScript materialization of typed, effect-ordered graph values.

Builds IR from validated operator schemas, never source strings or eval. Lists
remain inside the graph so mutating ATen list operators observe the same object.
"""


def materialize(graph, outputs, *, _fx_validation=False):
    import torch

    def value_type(spec):
        if spec.kind == "tensor":
            return torch._C.TensorType.get()
        if spec.kind == "scalar":
            return {
                "int": torch._C.IntType,
                "float": torch._C.FloatType,
                "bool": torch._C.BoolType,
                "complex": torch._C.ComplexType,
            }[spec.dtype].get()
        if spec.kind == "list":
            if not spec.elements and spec.element_type is None:
                raise ValueError(
                    "Torch lists require a declared homogeneous element type"
                )
            element = value_type(spec.element_type or spec.elements[0])
            if any(value_type(t) != element for t in spec.elements):
                raise ValueError(
                    "Torch lists require a declared homogeneous element type"
                )
            # Tensor list elements may have different shapes/dtypes while all
            # sharing the same TorchScript Tensor element type (cat/split).
            return torch._C.ListType(element)
        if spec.kind == "tuple":
            return torch._C.TupleType([value_type(t) for t in spec.elements])
        return torch._C.NoneType.get()

    ir = torch._C.Graph()
    values = {}
    for name in graph.inputs:
        values[name] = ir.addInput().setType(value_type(graph.values[name].type))
    for index, node in enumerate(graph.nodes):
        if any(dep >= index for dep in node.dependencies):
            raise ValueError("invalid effect order")
        inputs = [values[name] for name in node.inputs]
        if node.target == "aten.einsum.sublist":
            from nnsmith.einsum_sublist import lower_jit, validate

            sublists, output = validate(node)
            if any(graph.values[n].type.kind != "tensor" for n in node.inputs):
                raise ValueError("einsum operands must be tensors")
            for name, labels in zip(node.inputs, sublists):
                if len(graph.values[name].type.shape) != len(labels):
                    raise ValueError("einsum sublist rank mismatch")
            result_spec = graph.values[node.outputs[0]].type
            if result_spec.kind != "tensor" or len(result_spec.shape) != len(output):
                raise ValueError("einsum result rank mismatch")
            lowered = lower_jit(ir, inputs, sublists, output)
            values[node.outputs[0]] = lowered.output()
            continue
        if node.target == "prim.ListConstruct":
            if len(node.outputs) != 1 or node.attributes or node.effects:
                raise ValueError("invalid list construction")
            lowered = ir.create("prim::ListConstruct", inputs, 1)
        else:
            tokens = node.target.split(".")
            if len(tokens) != 3 or tokens[0] != "aten":
                raise ValueError("unsupported stateful target")
            op = getattr(getattr(torch.ops.aten, tokens[1]), tokens[2])
            schema = op._schema
            bound = node.attributes.get("bindings")
            if not isinstance(bound, dict) or set(node.attributes) - {
                "bindings",
                "budget_preflight",
            }:
                raise ValueError("ATen nodes require explicit schema bindings")
            preflight = node.attributes.get("budget_preflight")
            if preflight is not None and (
                not isinstance(preflight, dict)
                or preflight.get("status")
                not in {"checked", "unavailable", "not_requested"}
                or set(preflight) - {"status", "reason"}
            ):
                raise ValueError("invalid non-executable budget preflight metadata")
            arguments = []
            required_writes = set()
            schema_aliases = {}
            for arg in schema.arguments:
                binding = bound.get(arg.name)
                if binding is None:
                    if not arg.has_default_value():
                        raise ValueError("missing schema argument: " + arg.name)
                    arguments.append(ir.insertConstant(arg.default_value))
                elif set(binding) == {"input"}:
                    position = binding["input"]
                    if type(position) is not int or not 0 <= position < len(inputs):
                        raise ValueError("invalid input binding")
                    arguments.append(inputs[position])
                    source = graph.values[node.inputs[position]]
                    if arg.alias_info:
                        for alias in arg.alias_info.before_set:
                            schema_aliases.setdefault(alias, set()).update(
                                source.aliases
                            )
                        if arg.alias_info.is_write:
                            if source.type.kind == "list":
                                if source.container_alias not in source.aliases:
                                    raise ValueError(
                                        "mutable list requires a container alias"
                                    )
                                required_writes.add(source.container_alias)
                            else:
                                if not source.aliases:
                                    raise ValueError(
                                        "mutable tensor requires a storage alias"
                                    )
                                required_writes.update(source.aliases)
                elif set(binding) in ({"shape_of"}, {"stride_of"}):
                    key = next(iter(binding))
                    pos = binding[key]
                    if (
                        type(pos) is not int
                        or not 0 <= pos < len(inputs)
                        or graph.values[node.inputs[pos]].type.kind != "tensor"
                        or str(arg.type) != "List[int]"
                    ):
                        raise ValueError("invalid tensor shape binding")
                    size = ir.create(
                        "aten::size" if key == "shape_of" else "aten::stride",
                        [inputs[pos]],
                        1,
                    )
                    ir.appendNode(size)
                    arguments.append(size.output().setType(torch._C.ListType.ofInts()))
                elif set(binding) in (
                    {"size_of", "axis"},
                    {"size_of", "axis", "scale", "offset"},
                    {"size_of", "axis", "greater_than"},
                ):
                    position, axis = binding["size_of"], binding["axis"]
                    if type(position) is not int or not 0 <= position < len(inputs):
                        raise ValueError("invalid size source")
                    spec = graph.values[node.inputs[position]].type
                    types = {"bool"} if "greater_than" in binding else {"int", "number"}
                    if (
                        str(arg.type) not in types
                        or spec.kind != "tensor"
                        or type(axis) is not int
                        or not 0 <= axis < len(spec.shape)
                    ):
                        raise ValueError(
                            "invalid tensor axis or schema type for size binding"
                        )
                    size = ir.create(
                        "aten::size", [inputs[position], ir.insertConstant(axis)], 1
                    )
                    ir.appendNode(size)
                    extent = size.output().setType(torch._C.IntType.get())
                    if "greater_than" in binding:
                        threshold = binding["greater_than"]
                        if type(threshold) is not int:
                            raise ValueError("invalid extent threshold")
                        pred = ir.create(
                            "aten::gt", [extent, ir.insertConstant(threshold)], 1
                        )
                        ir.appendNode(pred)
                        extent = pred.output().setType(torch._C.BoolType.get())
                    if "scale" in binding:
                        import math

                        for key, operation in [("scale", "mul"), ("offset", "add")]:
                            n = binding[key]
                            if type(n) not in (int, float) or (
                                type(n) is float
                                and (not math.isfinite(n) or str(arg.type) == "int")
                            ):
                                raise ValueError("invalid affine extent coefficient")
                            calc = ir.create(
                                "aten::" + operation, [extent, ir.insertConstant(n)], 1
                            )
                            ir.appendNode(calc)
                            floating = (
                                type(n) is float
                                or extent.type() == torch._C.FloatType.get()
                            )
                            extent = calc.output().setType(
                                torch._C.FloatType.get()
                                if floating
                                else torch._C.IntType.get()
                            )
                    arguments.append(extent)
                elif set(binding) == {"literal"}:
                    arguments.append(ir.insertConstant(binding["literal"]))
                else:
                    raise ValueError("invalid schema binding")
            if set(bound) - {a.name for a in schema.arguments}:
                raise ValueError("unknown schema argument")
            if len(schema.returns) != len(node.outputs):
                raise ValueError("schema return arity mismatch")
            if not required_writes <= {effect.alias for effect in node.effects}:
                raise ValueError("schema mutation is missing an effect dependency")
            for result, name in zip(schema.returns, node.outputs):
                if result.alias_info:
                    required = set().union(
                        *(
                            schema_aliases.get(alias, set())
                            for alias in result.alias_info.before_set
                        )
                    )
                    if not required <= set(graph.values[name].aliases):
                        raise ValueError(
                            "returned view is missing input storage aliases"
                        )
            lowered = ir.create(schema.name, arguments, len(node.outputs))
        ir.appendNode(lowered)
        for name, value in zip(node.outputs, lowered.outputs()):
            values[name] = value.setType(value_type(graph.values[name].type))
        if (
            not _fx_validation
            and node.target != "prim.ListConstruct"
            and str(lowered.schema()) != str(schema)
        ):
            raise ValueError(
                "resolved overload differs from requested target: " + node.target
            )
    result = ir.create("prim::TupleConstruct", [values[name] for name in outputs], 1)
    result.output().setType(
        torch._C.TupleType([values[name].type() for name in outputs])
    )
    ir.appendNode(result)
    ir.registerOutput(result.output())
    ir.lint()
    if _fx_validation:
        # FX binds an OpOverload directly. JIT instead resolves packets from
        # input types, which can choose .float instead of .Scalar and cannot
        # distinguish overloads differing only in return type. Do not require
        # JIT overload selection for an FX graph; effect/binding validation
        # above remains mandatory.
        return ir
    return torch._C._create_function_from_graph("nnsmith_stateful", ir)


def materialize_fx(graph, outputs):
    """Build a Dynamo-traceable forward while preserving Python containers.

    JIT schema validation checks exact overloads/effects first. List sort uses
    Python's in-place method: calling torch.ops on a Python list would mutate
    the temporary boxed list and silently discard the intended state update.
    """
    import torch

    materialize(graph, outputs, _fx_validation=True)
    ir = torch.fx.Graph()
    values = {name: ir.placeholder(name) for name in graph.inputs}
    for node in graph.nodes:
        if node.target == "aten.einsum.sublist":
            from nnsmith.einsum_sublist import validate

            sublists, output = validate(node)
            arguments = []
            for name, labels in zip(node.inputs, sublists):
                arguments.extend((values[name], labels))
            arguments.append(output)
            # The public variadic frontend is Dynamo traceable. JIT above
            # independently validates the exact registered sublist overload.
            values[node.outputs[0]] = ir.call_function(torch.einsum, tuple(arguments))
            continue
        if node.target == "prim.ListConstruct":
            value = ir.call_function(
                list, (tuple(values[name] for name in node.inputs),)
            )
            values[node.outputs[0]] = value
            continue
        _, packet, overload = node.target.split(".")
        op = getattr(getattr(torch.ops.aten, packet), overload)
        bound = node.attributes["bindings"]
        args, kwargs = [], {}
        for arg in op._schema.arguments:
            binding = bound.get(arg.name)
            if binding is None:
                value = arg.default_value
            elif "input" in binding:
                value = values[node.inputs[binding["input"]]]
            elif "size_of" in binding:
                value = ir.call_method(
                    "size", (values[node.inputs[binding["size_of"]]], binding["axis"])
                )
                if "greater_than" in binding:
                    import operator

                    value = ir.call_function(
                        operator.gt, (value, binding["greater_than"])
                    )
                if "scale" in binding:
                    import operator

                    value = ir.call_function(operator.mul, (value, binding["scale"]))
                    value = ir.call_function(operator.add, (value, binding["offset"]))
            elif "shape_of" in binding:
                value = ir.call_method(
                    "size", (values[node.inputs[binding["shape_of"]]],)
                )
            elif "stride_of" in binding:
                value = ir.call_method(
                    "stride", (values[node.inputs[binding["stride_of"]]],)
                )
            else:
                value = binding["literal"]
            if arg.kwarg_only:
                kwargs[arg.name] = value
            else:
                args.append(value)
        if packet == "sort" and overload in {"Tensor", "bool", "int", "float"}:
            result = ir.call_method("sort", (args[0],), {"reverse": args[1]})
        else:
            result = ir.call_function(op, tuple(args), kwargs)
        if len(node.outputs) == 1:
            values[node.outputs[0]] = result
        elif node.outputs:
            import operator

            for index, name in enumerate(node.outputs):
                values[name] = ir.call_function(operator.getitem, (result, index))
    ir.output(tuple(values[name] for name in outputs))
    ir.lint()
    return torch.fx.GraphModule({}, ir)
