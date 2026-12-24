"""Makes the decoder that reads a whole staff in one call from homr's decoder, which makes one step in each call.

    make_decoder_loop.py <folder with homr's models> [<folder for the new file>, by default models/ of this repository]

Needs nothing but Python, and gives the same bytes each time. The new graph has homr's weights and does what the loop in
homr/transformer/decoder_inference.py does:

- `context`, the encoder's output, is the only input. The outputs are `tokens` [steps, 6], the numbers of the rhythm,
  pitch, lift, articulation, slur and position, and `coordinates` [steps, 2], x and y on the staff image. The last step
  is the one with the end token, unless there are 608 steps.
- The greedy loop is an ONNX Loop. Only the keys and values of the self attention go from step to step.
- The keys and values of the cross attention are computed once. homr gives the decoder the whole context at step 0 and
  only its first column afterwards, which the step graph appends to the keys and values each time. So at step n there
  are n equal columns after the 1280 of the context. Here one is kept, and only its score and values are repeated.
- The weights of the last three layers' cross attention also give the coordinates. The step graph computes them twice.

The rounding is that of the step graph as well, but for the coordinates. This matters, see docs/PORTING.md: one column
with ln(n) added to its score is simpler and the same in theory, but reads some staffs differently.
"""
import hashlib
import struct
import sys
from pathlib import Path

SOURCE = "decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx"
SOURCE_SHA256 = "a9ec701ded132e720807b1d0910bc6ee0677cba1c2807a4d4c82cdf5ba48c691"
TARGET = "decoder_loop_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx"
CHANGES = (
    "homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under CC BY-SA 4.0 "
    "(https://creativecommons.org/licenses/by-sa/4.0/). Changed by homr-rs, tools/make_decoder_loop.py: the same "
    "weights in a graph that decodes a whole staff in one Loop."
)
FLOAT, INT64, BOOL = 1, 7, 9
MICROSOFT = "com.microsoft"
HEADS, HEAD_SIZE, COLUMNS, STEPS, LAYERS = 8, 64, 1280, 608, 8
BEGIN, NO_NOTE, END = 1, 0, 2


# Protobuf: a message is a list of (field number, value), the value being an int, a float or bytes.
def varint(value: int) -> bytes:
    value &= 2**64 - 1
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def message(fields: list) -> bytes:
    out = []
    for number, value in fields:
        if isinstance(value, int):
            out.append(varint(number << 3) + varint(value))
        elif isinstance(value, float):
            out.append(varint(number << 3 | 5) + struct.pack("<f", value))
        else:
            value = value.encode() if isinstance(value, str) else value
            out += [varint(number << 3 | 2), varint(len(value)), value]
    return b"".join(out)


def read_message(data: memoryview):
    at = 0

    def read_varint() -> int:
        nonlocal at
        value = shift = 0
        while True:
            byte = data[at]
            at += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value

    while at < len(data):
        key = read_varint()
        if key & 7 == 0:
            yield key >> 3, read_varint()
        elif key & 7 == 2:
            size = read_varint()
            yield key >> 3, data[at : at + size]
            at += size
        elif key & 7 == 5:
            yield key >> 3, struct.unpack("<f", data[at : at + 4])[0]
            at += 4
        else:
            raise ValueError(f"field {key >> 3} of kind {key & 7}")


class Node:
    """The names of what a node takes and gives; its operator and attributes stay as they are in the file."""

    def __init__(self, inputs: list[str], outputs: list[str], op: str, rest: list):
        self.inputs, self.outputs, self.op, self.rest = inputs, outputs, op, rest

    @staticmethod
    def read(data: memoryview) -> "Node":
        fields = list(read_message(data))
        names = lambda number: [str(value, "utf-8") for n, value in fields if n == number]
        return Node(names(1), names(2), names(4)[0], [(n, v) for n, v in fields if n not in (1, 2, 3, 4)])

    def write(self) -> bytes:
        inputs, outputs = [(1, i) for i in self.inputs], [(2, o) for o in self.outputs]
        return message([*inputs, *outputs, (4, self.op), *self.rest])

    def renamed(self, names: dict[str, str]) -> "Node":
        new = lambda old: [names.get(name, name) for name in old]
        return Node(new(self.inputs), new(self.outputs), self.op, self.rest)


def node(op: str, inputs: list[str], outputs: list[str], domain: str = "", **attributes) -> Node:
    """Attributes may be an int, a float, a list of ints or, as `body`, a graph."""
    rest = [(7, domain)] if domain else []
    for name, value in attributes.items():
        if isinstance(value, int):
            fields = [(3, value), (20, 2)]
        elif isinstance(value, float):
            fields = [(2, value), (20, 1)]
        elif isinstance(value, list):
            fields = [*((8, v) for v in value), (20, 7)]
        else:
            fields = [(6, value), (20, 5)]
        rest.append((5, message([(1, name), *fields])))
    return Node(inputs, outputs, op, rest)


def constant(name: str, kind: int, dims: list[int], values: list) -> bytes:
    data = struct.pack(f"<{len(values)}{'q' if kind == INT64 else '?' if kind == BOOL else 'f'}", *values)
    return message([*((1, d) for d in dims), (2, kind), (8, name), (9, data)])


def described(name: str, kind: int, dims: list) -> bytes:
    """What an input or output is; dims may have names."""
    shape = message([(1, message([(1 if isinstance(d, int) else 2, d)])) for d in dims])
    return message([(1, name), (2, message([(1, message([(1, kind), (2, shape)]))]))])


def graph(name: str, nodes: list[Node], constants: list, inputs: list[bytes], outputs: list[bytes]) -> bytes:
    fields = [*((1, n.write()) for n in nodes), (2, name), *((5, c) for c in constants)]
    return message([*fields, *((11, i) for i in inputs), *((12, o) for o in outputs)])


def needed(nodes: list[Node], outputs) -> list[Node]:
    """The nodes the outputs depend on, in the same order."""
    wanted, result = set(outputs), []
    for n in reversed(nodes):
        if wanted.intersection(n.outputs):
            wanted.update(n.inputs)
            result.append(n)
    return result[::-1]


def cross_attention_before(attention: Node, first: dict[str, str]) -> list[Node]:
    """The keys with those of the first column at the end, the values, and those of the first column. For each head."""
    query, key, value = attention.inputs[:3]
    name, nodes = attention.outputs[0], []
    for columns in (key, first[key], value, first[value]):
        nodes.append(node("Reshape", [columns, "split_heads"], [f"{columns}/split"]))
        nodes.append(node("Transpose", [f"{columns}/split"], [f"{columns}/heads"], perm=[0, 2, 1, 3]))
    nodes.append(node("Concat", [f"{key}/heads", f"{first[key]}/heads"], [f"{name}/keys"], axis=2))
    nodes.append(node("Identity", [f"{value}/heads"], [f"{name}/values"]))
    nodes.append(node("Identity", [f"{first[value]}/heads"], [f"{name}/first_value"]))
    return nodes


def cross_attention(attention: Node) -> list[Node]:
    """One step of MultiHeadAttention with n more columns, which are all the same."""
    name = attention.outputs[0]
    of = lambda *names: [f"{name}/{n}" for n in names]
    return [
        node("Reshape", [attention.inputs[0], "heads"], of("query")),
        # FusedMatMul for its factor. MatMul has another way for one row, which rounds otherwise.
        node("FusedMatMul", of("query", "keys"), of("scores"), domain=MICROSOFT, transB=1, alpha=HEAD_SIZE**-0.5),
        node("Split", [*of("scores"), "context_and_first"], of("context_scores", "first_score"), axis=3),
        node("Expand", [*of("first_score"), "cache_len"], of("first_scores")),
        node("Concat", of("context_scores", "first_scores"), of("all_scores"), axis=3),
        node("Softmax", of("all_scores"), of("weights"), axis=3),
        node("Slice", [*of("weights"), "0", "columns", "3"], of("context_weights")),
        node("Slice", [*of("weights"), "columns", "end", "3"], of("first_weights")),
        node("MatMul", of("context_weights", "values"), of("context_result")),
        # Goes on adding where the line before stopped, in the same order: onnxruntime adds four products at a time.
        node("Concat", ["one_and_zeros", *of("first_weights")], of("rest_weights"), axis=3),
        node("Expand", [*of("first_value"), "first_values"], of("first_values")),
        node("Concat", [*of("context_result"), "zeros", *of("first_values")], of("rest_values"), axis=2),
        node("MatMul", of("rest_weights", "rest_values"), of("result")),
        node("Reshape", [*of("result"), "joined"], [name]),
    ]


def convert(source: memoryview) -> bytes:
    model = list(read_message(source))
    main = list(read_message(next(value for number, value in model if number == 7)))
    nodes = [Node.read(value) for number, value in main if number == 1]
    weights = {str(next(v for n, v in read_message(t) if n == 8), "utf-8"): t for number, t in main if number == 5}

    # What depends on the context alone: the keys and values of the cross attention.
    known, of_context, of_step = {"context", *weights}, [], []
    for n in nodes:
        if known.issuperset(n.inputs):
            of_context.append(n)
            known.update(n.outputs)
        else:
            of_step.append(n)
    first = {name: f"first/{name}" for n in of_context for name in n.outputs} | {"context": "first/context"}

    before = [node("Slice", ["context", "0", "1", "1"], ["first/context"]), *of_context]
    before += [n.renamed(first) for n in of_context]
    body = [
        # The step is also how often the first column was appended.
        node("Unsqueeze", ["step", "0"], ["cache_len"]),
        node("Concat", ["cache_len", "head_size"], ["first_values"], axis=0),
    ]
    weightings = []
    for n in of_step:
        if n.op == "MultiHeadAttention" and n.inputs[1] in known:
            before += cross_attention_before(n, first)
            body += cross_attention(n)
            weightings.append(f"{n.outputs[0]}/weights")
        elif n.outputs == ["/model/ReduceMean_1_output_0"]:
            # The mean over the last three layers and their heads.
            body.append(node("Concat", weightings[-3:], ["last_weights"], axis=1))
            body.append(node("ReduceMean", ["last_weights", "first_axes"], n.outputs, keepdims=0))
        else:
            body.append(n)

    # The step graph's inputs are the tokens of the step before, in the order of the output but for the position.
    given = ["rhythms", "pitchs", "lifts", "articulations", "slurs"]
    chosen = [f"best_{name}" for name in given] + ["best_positions"]
    body += [node("ArgMax", [n.replace("best", "out")], [n], axis=-1, keepdims=0) for n in chosen]
    body += [
        node("Concat", chosen, ["row"], axis=1),
        node("Squeeze", ["row", "0"], ["step_tokens"]),
        node("Equal", ["best_rhythms", "end_token"], ["ends"]),
        node("Not", ["ends"], ["goes_on_there"]),
        node("Reshape", ["goes_on_there", "scalar"], ["goes_on"]),
    ]
    caches = [i + j for i in range(0, 4 * LAYERS, 4) for j in (0, 1)]
    carried = [*given, *(f"cache_in{c}" for c in caches)]
    kept = [*chosen[:5], *(f"cache_out{c}" for c in caches)]
    step_outputs = ["goes_on", *kept, "step_tokens", "attention"]
    body = needed(body, step_outputs)
    body_graph = graph(
        "step",
        body,
        [],
        [described("step", INT64, []), described("going_on", BOOL, [])]
        + [described(name, INT64, [1, 1]) for name in given]
        + [described(f"cache_in{c}", FLOAT, [1, HEADS, "before", HEAD_SIZE]) for c in caches],
        [described("goes_on", BOOL, [])]
        + [described(name, INT64, [1, 1]) for name in chosen[:5]]
        + [described(f"cache_out{c}", FLOAT, [1, HEADS, "after", HEAD_SIZE]) for c in caches]
        + [described("step_tokens", INT64, [6]), described("attention", FLOAT, [2])],
    )
    starts = ["begin", *["no_note"] * 4, *(["empty"] * len(caches))]
    outputs = [*(f"last/{name}" for name in carried), "tokens", "coordinates"]
    loop = node("Loop", ["most_steps", "true", *starts], outputs, body=body_graph)

    new = {
        "0": (INT64, [1], [0]),
        "1": (INT64, [1], [1]),
        "3": (INT64, [1], [3]),
        "end": (INT64, [1], [2**31]),
        "scalar": (INT64, [0], []),
        "first_axes": (INT64, [3], [0, 1, 2]),
        "columns": (INT64, [1], [COLUMNS]),
        "context_and_first": (INT64, [2], [COLUMNS, 1]),
        "heads": (INT64, [4], [1, HEADS, 1, HEAD_SIZE]),
        "split_heads": (INT64, [4], [1, -1, HEADS, HEAD_SIZE]),
        "joined": (INT64, [3], [1, 1, HEADS * HEAD_SIZE]),
        "head_size": (INT64, [1], [HEAD_SIZE]),
        "one_and_zeros": (FLOAT, [1, HEADS, 1, 4], [1.0, 0.0, 0.0, 0.0] * HEADS),
        "zeros": (FLOAT, [1, HEADS, 3, HEAD_SIZE], [0.0] * (HEADS * 3 * HEAD_SIZE)),
        "most_steps": (INT64, [], [STEPS]),
        "true": (BOOL, [], [True]),
        "begin": (INT64, [1, 1], [BEGIN]),
        "no_note": (INT64, [1, 1], [NO_NOTE]),
        "end_token": (INT64, [1, 1], [END]),
        "empty": (FLOAT, [1, HEADS, 0, HEAD_SIZE], []),
    }
    of_body = {name for n in body for name in n.inputs}
    outer = [*needed(before, of_body), loop]
    used = of_body.union(*(n.inputs for n in outer))
    constants = [t for name, t in weights.items() if name in used]
    constants += [constant(name, *what) for name, what in new.items()]
    main_graph = graph(
        "staff",
        outer,
        constants,
        [described("context", FLOAT, [1, COLUMNS, HEADS * HEAD_SIZE])],
        [described("tokens", INT64, ["steps", 6]), described("coordinates", FLOAT, ["steps", 2])],
    )
    # The version of the format and of the operators, as in homr's file.
    kept_fields = [(number, value) for number, value in model if number in (1, 8)]
    return message([*kept_fields, (2, "homr-rs"), (6, CHANGES), (7, main_graph)])


def main() -> None:
    source = Path(sys.argv[1]) / SOURCE
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "models"
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        sys.exit(f"{source} is not homr's file")
    result = convert(memoryview(data))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / TARGET).write_bytes(result)
    print(f"{folder / TARGET}\nsha256 {hashlib.sha256(result).hexdigest()}")


main()
