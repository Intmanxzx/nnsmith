"""Validated variadic einsum bridge for TorchScript and Dynamo."""


def validate(node):
    if (
        set(node.attributes) != {"sublists", "output_sublist"}
        or node.effects
        or len(node.outputs) != 1
    ):
        raise ValueError("invalid einsum sublist attributes or effects")
    lists = node.attributes["sublists"]
    output = node.attributes["output_sublist"]
    if not isinstance(lists, list) or not lists or len(lists) != len(node.inputs):
        raise ValueError("einsum requires one sublist per tensor")
    for labels in lists + [output]:
        if not isinstance(labels, list) or any(
            type(i) is not int or not 0 <= i < 52 for i in labels
        ):
            raise ValueError("einsum subscript must be an integer in [0,52)")
    if len(set(output)) != len(output) or not set(output) <= set(
        i for labels in lists for i in labels
    ):
        raise ValueError("invalid einsum output subscripts")
    return lists, output


def lower_jit(ir, tensors, sublists, output):
    import torch

    def label_list(labels):
        node = ir.create(
            "prim::ListConstruct", [ir.insertConstant(i) for i in labels], 1
        )
        ir.appendNode(node)
        return node.output().setType(torch._C.ListType.ofInts())

    arguments = []
    for tensor, labels in zip(tensors, sublists):
        arguments.extend((tensor, label_list(labels)))
    arguments.append(label_list(output))
    node = ir.create("aten::einsum", arguments, 1)
    ir.appendNode(node)
    node.output().setType(torch._C.TensorType.get())
    if str(node.schema()) != str(torch.ops.aten.einsum.sublist._schema):
        raise ValueError("einsum did not resolve the sublist overload")
    return node


def execute_exact(tensors, sublists, output):
    import torch

    ir = torch._C.Graph()
    args = [ir.addInput().setType(torch._C.TensorType.get()) for _ in tensors]
    node = lower_jit(ir, args, sublists, output)
    ir.registerOutput(node.output())
    ir.lint()
    return torch._C._create_function_from_graph("nnsmith_einsum_sublist", ir)(*tensors)
