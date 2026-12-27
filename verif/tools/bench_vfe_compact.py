"""Compare V5 VFE S/M on the installed KV260 PillarHist-VFE20 frame set.

Both bundles must use the same calibration. The existing libpost.so is the
dense FP32 reference, with class-agnostic BEV NMS, 4096 pre- and 500 post-NMS.
This is paired parity testing, not a labelled validation-set AP evaluation.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
from anf_runtime import ANFGraphRunner
from compact import CompactDecoder
from check_compact import reference


def measure(runner, args):
    dm, cm = [json.loads((p / "manifest.json").read_text()) for p in (args.dense, args.compact)]
    assert dm["inputs"] == cm["inputs"]
    assert cm["compact"]["confidence"] == .1
    scales = {o["name"]: o["scale"] for o in dm["outputs"]}
    assert scales == {o["name"]: o["scale"] for o in cm["compact"]["heads"][0]["branches"]}
    frames = sorted((args.pillar / "data").glob("frame_*/golden_int8_nhwc.bin"))
    if not frames:
        raise ValueError("No PillarHist frames")
    # Use the exact single-frame calibration ratio. Rounding the serialized
    # decimal scale can turn an exact 63.5 into 63.49999999999997.
    scale = float(np.fromfile(frames[0], np.int8).max()) / 127.
    np.testing.assert_allclose(scale, dm["inputs"][0]["scale"], rtol=1e-12)
    # Match the installed V5 models' six-anchor layout, grid endpoints and label IDs.
    anchors = [[z, dx, dy, dz, yaw] for z, dx, dy, dz in
               [(-1., 3.9, 1.6, 1.56), (.265, .8, .6, 1.73), (.265, 1.76, .6, 1.73)]
               for yaw in (0., 1.57)]
    decoder = CompactDecoder(cm, {"cls": dict(grid=[0, -39.68, 69.12/215, 79.36/247],
                                               anchors=anchors, first_class=1, dir_offset=.78539)})
    dense_fn = ct.CDLL(str(args.pillar / "realtime/libpost.so")).postprocess
    dense_fn.argtypes = [ct.c_void_p]*3 + [ct.c_float, ct.c_void_p]
    dense_fn.restype = ct.c_int
    buffer = np.empty((500, 10), np.float32)

    def dense_nms(data):
        arrays = [np.ascontiguousarray(data[k], np.float32) for k in ("cls", "box", "dir")]
        count = dense_fn(*(a.ctypes.data for a in arrays), .1, buffer.ctypes.data)
        if not 0 <= count <= 500:
            raise ValueError("Invalid reference postprocessing result")
        return buffer[:count, [2, 3, 4, 5, 6, 7, 8, 1, 0]]

    def sparse_nms(data):
        # Stage only valid records in cache before random reads during NMS.
        return decoder(data.copy(), .1, .01, class_agnostic=True, pre_nms_topk=4096, max_det=500)

    golden = {}
    dense_size = sum(o["size_bytes"] for o in dm["outputs"])
    dense_writes = {}
    results = dict(clock_mhz=runner.freq_mhz, frames=len(frames), repeats=args.repeats,
                   confidence=.1, iou=.01, matched={})
    for name, bundle, fn in [("dense", args.dense, dense_nms), ("compact", args.compact, sparse_nms)]:
        runner.load_bundle(bundle)
        times = []
        for path in frames:
            # Copy the same quantized NHWC16 input to CMA outside the timing window.
            raw = np.fromfile(path, np.int8).reshape(1, 496, 432, 20)
            target, _ = runner.get_input_buffer()
            target.fill(0)
            target[..., :20] = np.clip(np.rint(raw.astype(np.float64)/scale), -127, 127)
            del target
            if name == "dense":
                heads, _ = runner.infer()
                expected = reference(cm, heads)
                if path == frames[0]:
                    with np.load(args.dense / "golden_heads.npz") as ref:
                        for key, values in heads.items():
                            np.testing.assert_array_equal(values, ref[key])
                    np.testing.assert_array_equal(expected, np.fromfile(args.compact / "golden.bin", np.uint8))
                gold = dense_nms({k: v.astype(np.float32)*scales[k] for k, v in heads.items()})
                golden[path] = (expected, gold.copy())
            expected, gold = golden[path]
            for i in range(args.repeats+1):
                start = time.perf_counter_ns()
                data, perf = runner.infer(dequantize=(name == "dense"))
                middle = time.perf_counter_ns()
                det = fn(data)
                end = time.perf_counter_ns()
                written = int(perf["dma_wr_beats"]) * 16
                if name == "dense":
                    dense_writes[path] = written
                else:
                    np.testing.assert_equal(dense_writes[path] - written, dense_size - data.nbytes)
                    np.testing.assert_array_equal(data, expected, err_msg=path.parent.name)
                    results["matched"][path.parent.name] = dict(boxes=len(det), head_bytes=data.nbytes)
                np.testing.assert_allclose(det[:, :7], gold[:, :7], rtol=0, atol=2e-5, err_msg=path.parent.name)
                np.testing.assert_allclose(det[:, 7], gold[:, 7], rtol=0, atol=1e-6)
                np.testing.assert_array_equal(det[:, 8], gold[:, 8])
                if i:
                    times.append([perf["hw_us"]/1000, perf["output_us"]/1000,
                                  (end-middle)/1e6, (end-start)/1e6, perf["dma_wr_beats"]*16])
        a = np.asarray(times)
        results[name] = dict(hw_ms=a[:, 0].mean(), output_ms=a[:, 1].mean(),
                             decode_nms_ms=a[:, 2].mean(), decode_nms_p95_ms=np.percentile(a[:, 2], 95),
                             total_ms=a[:, 3].mean(), total_p95_ms=np.percentile(a[:, 3], 95),
                             total_wr_bytes=a[:, 4].mean())
    avg_size = np.mean([row["head_bytes"] for row in results["matched"].values()])
    results["head_reduction_pct"] = 100*(1-avg_size/dense_size)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("--pillar", required=True, type=Path)
    parser.add_argument("--bit", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with ANFGraphRunner(args.bit) as runner:
        print(json.dumps(measure(runner, args), indent=2))
