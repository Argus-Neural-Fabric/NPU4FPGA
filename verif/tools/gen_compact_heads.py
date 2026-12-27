"""Build deterministic compact-head ONNX fixtures. Requires onnx and numpy."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def tensor(name, channels):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, channels, 4, 7])

    def save(tag, outputs, fused=False):
        nodes, params = [], []

        def conv(src, dest, c_in, c_out):
            w = rng.normal(0, .1, (c_out, c_in, 1, 1)).astype(np.float32)
            params.append(numpy_helper.from_array(w, name="W_"+dest))
            nodes.append(helper.make_node("Conv", [src, "W_"+dest], [dest], kernel_shape=[1, 1]))

        if fused:
            for branch in ("a", "b"):
                conv("input", branch, 16, 16)
            nodes.append(helper.make_node("Concat", ["a", "b"], ["cat"], axis=1))
        for name, channels in outputs:
            conv("cat" if fused else "input", name, 32 if fused else 16, channels)
        graph = helper.make_graph(nodes, tag, [tensor("input", 16)],
                                  [tensor(*o) for o in outputs], params)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        onnx.checker.check_model(model)
        onnx.save(model, out / (tag + ".onnx"))

    # Non-zero garbage in the aligned tail of each score prefix must be ignored.
    for name, channels in (("cp3_test", 24), ("dfl80_p3", 144), ("cp3_wide", 27)):
        save(name, [(name, channels)])
    # Reverse branch order to catch dependence on the graph's declaration order.
    save("cp_split", [("reg", 8), ("hm", 3)], fused=True)
    save("dfl_split", [("dfl", 64), ("cls", 80)], fused=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    generate(parser.parse_args().out)
