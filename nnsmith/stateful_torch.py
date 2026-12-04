"""TorchScript materialization of typed, effect-ordered graph values.

Builds IR from validated operator schemas, never source strings or eval. Lists
remain inside the graph so mutating ATen list operators observe the same object.
"""


def materialize(graph, outputs):
    import torch

    def value_type(spec):
        if spec.kind == 'tensor':
            return torch._C.TensorType.get()
        if spec.kind == 'scalar':
            return {'int': torch._C.IntType, 'float': torch._C.FloatType,
                    'bool': torch._C.BoolType, 'complex': torch._C.ComplexType}[spec.dtype].get()
        if spec.kind == 'list':
            if not spec.elements or any(t != spec.elements[0] for t in spec.elements):
                raise ValueError('Torch lists require a declared homogeneous element type')
            return torch._C.ListType(value_type(spec.elements[0]))
        if spec.kind == 'tuple':
            return torch._C.TupleType([value_type(t) for t in spec.elements])
        return torch._C.NoneType.get()

    ir = torch._C.Graph()
    values = {}
    for name in graph.inputs:
        values[name] = ir.addInput().setType(value_type(graph.values[name].type))
    for index, node in enumerate(graph.nodes):
        if any(dep >= index for dep in node.dependencies):
            raise ValueError('invalid effect order')
        inputs = [values[name] for name in node.inputs]
        if node.target == 'prim.ListConstruct':
            if len(node.outputs) != 1 or node.attributes or node.effects:
                raise ValueError('invalid list construction')
            lowered = ir.create('prim::ListConstruct', inputs, 1)
        else:
            tokens = node.target.split('.')
            if len(tokens) != 3 or tokens[0] != 'aten':
                raise ValueError('unsupported stateful target')
            op = getattr(getattr(torch.ops.aten, tokens[1]), tokens[2])
            schema = op._schema
            bound = node.attributes.get('bindings')
            if not isinstance(bound, dict) or set(node.attributes) != {'bindings'}:
                raise ValueError('ATen nodes require explicit schema bindings')
            arguments = []
            required_writes = set()
            schema_aliases = {}
            for arg in schema.arguments:
                binding = bound.get(arg.name)
                if binding is None:
                    if not arg.has_default_value():
                        raise ValueError('missing schema argument: ' + arg.name)
                    arguments.append(ir.insertConstant(arg.default_value))
                elif set(binding) == {'input'}:
                    position = binding['input']
                    if type(position) is not int or not 0 <= position < len(inputs):
                        raise ValueError('invalid input binding')
                    arguments.append(inputs[position])
                    source = graph.values[node.inputs[position]]
                    if arg.alias_info:
                        for alias in arg.alias_info.before_set:
                            schema_aliases.setdefault(alias, set()).update(source.aliases)
                        if arg.alias_info.is_write:
                            if source.type.kind == 'list':
                                if source.container_alias not in source.aliases:
                                    raise ValueError('mutable list requires a container alias')
                                required_writes.add(source.container_alias)
                            else:
                                if not source.aliases:
                                    raise ValueError('mutable tensor requires a storage alias')
                                required_writes.update(source.aliases)
                elif set(binding) == {'literal'}:
                    arguments.append(ir.insertConstant(binding['literal']))
                else:
                    raise ValueError('invalid schema binding')
            if set(bound) - {a.name for a in schema.arguments}:
                raise ValueError('unknown schema argument')
            if len(schema.returns) != len(node.outputs):
                raise ValueError('schema return arity mismatch')
            if not required_writes <= {effect.alias for effect in node.effects}:
                raise ValueError('schema mutation is missing an effect dependency')
            for result, name in zip(schema.returns, node.outputs):
                if result.alias_info:
                    required = set().union(*(schema_aliases.get(alias, set())
                                             for alias in result.alias_info.before_set))
                    if not required <= set(graph.values[name].aliases):
                        raise ValueError('returned view is missing input storage aliases')
            lowered = ir.create(schema.name, arguments, len(node.outputs))
        ir.appendNode(lowered)
        for name, value in zip(node.outputs, lowered.outputs()):
            values[name] = value.setType(value_type(graph.values[name].type))
        if node.target != 'prim.ListConstruct' and str(lowered.schema()) != str(schema):
            raise ValueError('resolved overload differs from requested target: ' + node.target)
    result = ir.create('prim::TupleConstruct', [values[name] for name in outputs], 1)
    result.output().setType(torch._C.TupleType([values[name].type() for name in outputs]))
    ir.appendNode(result)
    ir.registerOutput(result.output())
    ir.lint()
    return torch._C._create_function_from_graph('nnsmith_stateful', ir)


def materialize_fx(graph, outputs):
    """Build a Dynamo-traceable forward while preserving Python containers.

    JIT schema validation checks exact overloads/effects first. List sort uses
    Python's in-place method: calling torch.ops on a Python list would mutate
    the temporary boxed list and silently discard the intended state update.
    """
    import torch
    materialize(graph, outputs)
    ir = torch.fx.Graph()
    values = {name: ir.placeholder(name) for name in graph.inputs}
    for node in graph.nodes:
        if node.target == 'prim.ListConstruct':
            value = ir.call_function(list, (tuple(values[name] for name in node.inputs),))
            values[node.outputs[0]] = value
            continue
        _, packet, overload = node.target.split('.')
        op = getattr(getattr(torch.ops.aten, packet), overload)
        bound = node.attributes['bindings']
        args, kwargs = [], {}
        for arg in op._schema.arguments:
            binding = bound.get(arg.name)
            if binding is None:
                value = arg.default_value
            elif 'input' in binding:
                value = values[node.inputs[binding['input']]]
            else:
                value = binding['literal']
            if arg.kwarg_only:
                kwargs[arg.name] = value
            else:
                args.append(value)
        if packet == 'sort' and overload in {'Tensor', 'bool', 'int', 'float'}:
            result = ir.call_method('sort', (args[0],), {'reverse': args[1]})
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
