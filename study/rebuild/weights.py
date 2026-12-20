"""Read inline initializers from this exact pinned ONNX model, without an ONNX runtime."""
import numpy as np
from shared import PINS, check, verify

def varint(buf, pos):
    value = 0
    for shift in range(0, 70, 7):
        byte = buf[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("Bad varint")

def fields(buf):
    pos = 0
    while pos < len(buf):
        tag, pos = varint(buf, pos)
        wire = tag & 7
        if wire == 0:
            value, pos = varint(buf, pos)
        else:
            if wire == 2:
                size, pos = varint(buf, pos)
            else:
                size = {1: 8, 5: 4}[wire]
            value = buf[pos:pos+size]
            check(len(value) == size, "Truncated field")
            pos += size
        yield tag >> 3, value

def export(raw, out):
    path = raw / "bge.onnx"
    verify(path, PINS["sources"]["bge.onnx"]["sha256"])
    graph, = [v for k,v in fields(memoryview(path.read_bytes())) if k == 7]
    tensors = {}
    for k, tensor in fields(graph):
        if k != 5:
            continue
        items = list(fields(tensor))
        meta = dict(items)
        name = bytes(meta[8]).decode()
        check(name not in tensors, name)
        shape = tuple(v for tag,v in items if tag == 1)
        dtype = {1:"<f4", 6:"<i4", 7:"<i8"}[meta[2]]
        tensors[name] = np.frombuffer(meta[9], dtype).reshape(shape)
    tmp = out / "weights.partial.npz"
    np.savez(tmp, **tensors)
    verify(tmp, PINS["weight"])
    tmp.replace(out / "weights.npz")
    print("PASS ONNX", len(tensors), PINS["weight"], flush=True)

if __name__ == "__main__":
    import sys
    from pathlib import Path
    export(*[Path(p).resolve() for p in sys.argv[1:]])
