"""Compare dense YOLOv5s and compact bundles on identical input, including PS NMS.

Without --bit, replay the compiler goldens on CPU only. With --bit, compare on
the same KV260 overlay and check both paths against their compiler references.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
from anf_runtime import ANFGraphRunner
from compact import CompactDecoder
from detection import ANCHORS, STRIDES, HEAD_NAMES, decode_yolov5


def measure(args, runner=None):
    dense, compact = args.dense, args.compact
    dm, cm = (json.loads((p / "manifest.json").read_text()) for p in (dense, compact))
    np.testing.assert_array_equal(np.load(dense / "sample_input.npy"), np.load(compact / "sample_input.npy"))
    scales = {o["name"]: o["scale"] for o in dm["outputs"]}
    for h in cm["compact"]["heads"]:
        b = h["branches"][0]
        np.testing.assert_allclose(scales[b["name"]], b["scale"], rtol=1e-6)
    with np.load(dense / "golden_heads.npz") as f:
        gold = {name: f[name] for name in HEAD_NAMES}
    packed = np.fromfile(compact / "golden.bin", np.uint8)
    dense_input = {k: a.astype(np.float32)*scales[k] for k, a in gold.items()}
    dec = CompactDecoder(cm, {k: {"stride": s, "anchors": a}
                             for k, s, a in zip(HEAD_NAMES, STRIDES, ANCHORS)},
                         args.library)
    size = dm["inputs"][0]["shape"][-2:]

    def baseline(data):
        return decode_yolov5(data, size, 1., (0., 0.), args.conf, args.iou)

    def sparse(data):
        det = dec(data, args.conf, args.iou)
        half = det[:, 3:5] * .5
        boxes = np.concatenate((det[:, :2]-half, det[:, :2]+half), axis=1)
        np.clip(boxes, 0, np.tile(np.asarray(size[::-1])-1, 2), out=boxes)
        return boxes, det[:, 7], det[:, 8].astype(np.int64)

    ref = baseline(dense_input)
    result = {"runs": args.iters, "confidence": args.conf, "iou": args.iou,
              "source": "KV260 inference" if runner else "CPU golden replay",
              "boxes": len(ref[0])}
    if runner:
        result["clock_mhz"] = runner.freq_mhz
    for name, path, fn, sample in (("dense",dense,baseline,dense_input),
                                   ("compact",compact,sparse,packed)):
        if runner:
            runner.load_bundle(str(path), cacheable=args.cacheable)
            for overlap in (False, True):
                actual, _ = runner.infer(overlap=overlap)
                if name == "compact":
                    np.testing.assert_array_equal(actual, packed)
                else:
                    for k in gold:
                        np.testing.assert_array_equal(actual[k], gold[k])
            if name == "compact":
                runner.set_compact_thresholds(args.conf)
        elif args.conf < cm["compact"]["confidence"]:
            raise ValueError("Golden replay threshold is lower than the compiled prefilter")
        times = []
        for i in range(args.iters+2):
            start = time.perf_counter_ns()
            if runner:
                sample, perf = runner.infer(overlap=True, dequantize=name == "dense")
            t = time.perf_counter_ns()
            out = fn(sample)
            end = time.perf_counter_ns()
            np.testing.assert_allclose(out[0], ref[0], rtol=0, atol=.001)
            np.testing.assert_allclose(out[1], ref[1], rtol=0, atol=1e-6)
            np.testing.assert_array_equal(out[2], ref[2])
            if i>=2:
                times.append([(end-t)/1e6, (end-start)/1e6] + (
                    [perf["hw_us"]/1000, perf["output_us"]/1000, perf["dma_wr_beats"]*16] if runner else []))
        a = np.asarray(times)
        nbytes = sample.nbytes if name == "compact" else sum(o["size_bytes"] for o in dm["outputs"])
        stats = {"head_bytes": nbytes, "decode_nms_ms": a[:,0].mean(),
                 "decode_nms_p95_ms": np.percentile(a[:,0],95)}
        if runner:
            stats.update(hw_ms=a[:,2].mean(), output_ms=a[:,3].mean(),
                         total_wr_bytes=a[:,4].mean(), total_ms=a[:,1].mean(),
                         total_p95_ms=np.percentile(a[:,1],95))
        result[name] = stats
    result["head_reduction_pct"] = 100*(1-result["compact"]["head_bytes"]/result["dense"]["head_bytes"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dense", type=Path)
    p.add_argument("compact", type=Path)
    p.add_argument("--bit")
    p.add_argument("--library")
    p.add_argument("--conf", type=float, default=.35)
    p.add_argument("--iou", type=float, default=.45)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--cacheable", action="store_true")
    args = p.parse_args()
    if args.iters < 1:
        p.error("--iters must be positive")
    if args.bit:
        with ANFGraphRunner(args.bit) as runner:
            report = measure(args, runner)
    else:
        report = measure(args)
    print(json.dumps(report, indent=2))
