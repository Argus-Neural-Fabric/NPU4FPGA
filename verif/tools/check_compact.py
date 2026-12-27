"""Independently reconstruct the three record formats from dense INT8 tensors.

Run on a host with compiler goldens, or pass --bit to check actual KV260
records with the model default and with every anchor forced through the filter.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "runtime"))
from anf_runtime import ANFGraphRunner


def reference(meta, dense, all_hits=False):
    chunks = []
    conf = meta["compact"]["confidence"]
    for index, head in enumerate(meta["compact"]["heads"]):
        parts = head["branches"]
        values = [dense[b["name"]][0].transpose(1, 2, 0) for b in parts]
        first = values[0]
        h, w = first.shape[:2]
        limit = -128 if all_hits else int(np.clip(np.floor(np.log(conf/(1-conf))/parts[0]["scale"]), -128, 127))
        n, p = head["scores"], head["payload"]
        kind = head["kind"]
        if kind == "vfe":
            scores, box, direction = (v.reshape(h, w, 6, -1) for v in values)
            payload = np.concatenate((scores, direction, box), axis=-1)
        elif kind == "yolov5":
            payload = first.reshape(h, w, 3, 6)
            scores = payload[..., 4:5]
        else:
            prefix = (n+15)//16*16
            scores = first[..., None, :n]
            reg = values[1] if len(values)>1 else first[..., prefix:prefix+p]
            reg = reg[..., None, :]
            if head["mode"] == 0:
                payload = np.concatenate((scores,reg), axis=-1)
            else:
                payload = np.zeros((h,w,1,head["record_bytes"]-4), dtype=np.int8)
                payload[..., 12:12+n] = scores
                payload[..., 12+prefix:12+prefix+p] = reg
        y,x,a = np.where(np.max(scores, axis=-1) >= limit)
        data = np.zeros((len(y), head["record_bytes"]), dtype=np.uint8)
        header = (y | (x<<10) | (a<<20) | (index<<27) | (head["mode"]<<30)).astype("<u4")
        data[:,:4] = header.view(np.uint8).reshape(-1,4)
        data[:,4:4+payload.shape[-1]] = payload[y,x,a].view(np.uint8)
        chunks.append(data.ravel())
    return np.concatenate(chunks)


def compare(actual, expected, meta):
    # Terminal heads can execute in a different order from ONNX graph outputs.
    # Preserve strip order within each head while allowing different head order.
    if np.array_equal(actual, expected):
        return
    def split(buf):
        out = [bytearray() for h in meta["compact"]["heads"]]
        pos = 0
        while pos < len(buf):
            i = (int(buf[pos+3]) >> 3) & 7
            end = pos + meta["compact"]["heads"][i]["record_bytes"]
            out[i].extend(buf[pos:end].tobytes())
            pos = end
        return out
    for a,b in zip(split(actual),split(expected)):
        np.testing.assert_array_equal(np.frombuffer(a,np.uint8),np.frombuffer(b,np.uint8))


def check(folder, runner=None):
    m = json.loads((folder/"manifest.json").read_text())
    with np.load(folder/"golden_heads.npz") as g:
        expected = reference(m,g)
        full = reference(m,g,True)
    if full.size != m["outputs"][0]["size_bytes"]:
        raise ValueError("Worst-case allocation mismatch")
    default = np.fromfile(folder/"golden.bin",np.uint8)
    compare(default,expected,m)
    if runner:
        runner.load_bundle(folder, cacheable=True)
        for overlap in (False, True):
            runner.set_compact_thresholds()
            actual, _ = runner.infer(overlap=overlap)
            np.testing.assert_array_equal(actual, default)
            runner.set_compact_thresholds(1e-100)
            actual, _ = runner.infer(overlap=overlap)
            compare(actual,full,m)
    print(f"{folder.name} default={default.size} full={full.size} "
          f"reduction={100*(1-default.size/full.size):.3f}% vs all-hit records "
          f"source={'PL+golden' if runner else 'golden'} mismatches=0", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles",type=Path,nargs="+")
    parser.add_argument("--bit")
    args=parser.parse_args()
    if args.bit:
        with ANFGraphRunner(args.bit) as runner:
            for bundle in args.bundles:
                check(bundle,runner)
    else:
        for bundle in args.bundles:
            check(bundle)
