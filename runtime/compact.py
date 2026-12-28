"""Sparse detection records returned by ANFGraphRunner (compact format 1)."""
import ctypes as ct
import math
import os
from pathlib import Path
import numpy as np


class _Head(ct.Structure):
    _fields_ = [(k, ct.c_int32) for k in
                ("kind", "mode", "scores", "pay", "bytes", "width", "height", "first_class")] + [
        ("scale", ct.c_float), ("reg", ct.c_float), ("reserved", ct.c_float),
        ("stride", ct.c_float), ("grid", ct.c_float * 4),
        ("anchors", (ct.c_float * 5) * 3), ("padding", ct.c_float * 16)]


def _descriptor(h, config):
    """Keep all size checks on the Python side of the native interface."""
    desc = _Head()
    kind = h["kind"]
    desc.kind = ("yolov5", "dfl", "centerpoint").index(kind)
    branches = h["branches"]
    _, _, height, width = branches[0]["shape"]
    desc.height, desc.width = height, width
    desc.scale = branches[0]["scale"]
    desc.reg = branches[1]["scale"] if len(branches) > 1 else desc.scale
    desc.first_class = config.get("first_class", 0)
    if not (0 < width <= 1024 and 0 < height <= 1024 and
            all(math.isfinite(x) and x > 0 for x in (desc.scale, desc.reg))):
        raise ValueError("Invalid head dimensions or scales")
    mode, n, p = h["mode"], h["scores"], h["payload"]
    count = 16
    if kind == "yolov5":
        valid = (mode, n, p) == (0, 3, 6)
        n = 1
    else:
        valid = (1 <= n <= 128 and (p == 64 if kind == "dfl" else 8 <= p <= 11)
                 and (mode == 1 or (mode == 0 and n+p <= 12)))
        if mode == 1:
            count = 16 * (1 + (n+15)//16 + (p+15)//16)
    if not valid or count != h["record_bytes"]:
        raise ValueError("Invalid compact head layout")
    desc.mode, desc.scores, desc.pay, desc.bytes = mode, n, p, count
    if kind == "centerpoint":
        grid = np.asarray(config["grid"], dtype=np.float32)
        if grid.shape != (4,) or not np.isfinite(grid).all() or min(grid[2:]) <= 0:
            raise ValueError("Expected grid = [origin_x, origin_y, step_x, step_y]")
        desc.grid[:] = grid
    else:
        desc.stride = config["stride"]
        if not math.isfinite(desc.stride) or desc.stride <= 0:
            raise ValueError("Invalid model stride")
    if kind == "yolov5":
        anchors = np.asarray(config["anchors"], dtype=np.float32)
        shape = (3, 2)
        if anchors.shape != shape or not np.isfinite(anchors).all():
            raise ValueError(f"Expected {shape} anchor parameters")
        for i, row in enumerate(anchors):
            desc.anchors[i][:len(row)] = row
    return desc


class CompactDecoder:
    """One reusable decoder per loaded model. Config is keyed by the first branch name."""

    def __init__(self, manifest, config, library=None):
        meta = manifest["compact"]
        heads = meta["heads"]
        if meta["format"] != 1 or not 1 <= len(heads) <= 8:
            raise ValueError("Invalid compact format or head count")
        names = [h["branches"][0]["name"] for h in heads]
        # Match the compiler's single-class, three-anchor YOLOv5 export contract.
        levels = {"p3": 3, "p4": 4, "p5": 5}
        for head, name in zip(heads, names):
            if head["kind"] == "yolov5" and name not in levels:
                raise ValueError(f"Expected YOLOv5 branch p3, p4 or p5, got {name!r}")
        self.heads = (_Head * len(heads))(*[
            _descriptor(h, config[name]) for h, name in zip(heads, names)])
        self._yolo = all(h.kind == 0 for h in self.heads)
        if self._yolo:
            self._scales = np.asarray([h.scale for h in self.heads], dtype=np.float32)
            self._levels = np.asarray([levels[name] for name in names])
        if library is None:
            library = Path(__file__).with_name("postproc_neon.dll" if os.name == "nt" else "postproc_neon.so")
        fn = ct.CDLL(str(library)).anf_postprocess
        fn.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(_Head), ct.c_int, ct.c_float,
                       ct.c_float, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
        fn.restype = ct.c_int
        self._fn = fn

    def _yolo_order(self, data, confidence):
        # Match the dense decoder's [scale, anchor, y, x] traversal BEFORE
        # NumPy argsort. INT8 score ties are frequent and change which box wins.
        rows = data.reshape(-1, 16)
        hdr = rows[:, :4].copy().view("<u4").ravel()
        head = (hdr >> 27) & 7
        if np.any(head >= len(self.heads)) or np.any(hdr & 0xc7800000) or np.any(((hdr>>20)&7) >= 3):
            raise ValueError("Invalid YOLO candidate header")
        z = rows[:, 8:10].view(np.int8) * self._scales[head, None]
        prob = 1.0 / (1.0 + np.exp(-np.clip(z, -60., 60.)))
        scores = prob[:, 0] * prob[:, 1]
        idx = np.flatnonzero(scores >= confidence)
        order = np.lexsort(((hdr[idx]>>10)&1023, hdr[idx]&1023, (hdr[idx]>>20)&7,
                            self._levels[head[idx]]))
        idx = idx[order]
        return rows[idx[scores[idx].argsort()[::-1]]]

    def __call__(self, records, confidence, iou, *, multi_label=False, max_det=None,
                 class_agnostic=False, pre_nms_topk=None):
        """Return [cx,cy,z,dx,dy,dz,yaw,score,class]. Use matching PL confidence."""
        if not (0 < confidence < 1 and 0 <= iou <= 1):
            raise ValueError("Invalid confidence or IoU")
        data = np.asarray(records)
        if data.dtype not in (np.uint8, np.int8) or data.nbytes > 0xfffff0 or data.nbytes % 16:
            raise ValueError("Expected 16-byte aligned INT8 records")
        data = np.ascontiguousarray(data)
        if self._yolo:
            data = self._yolo_order(data, confidence)
        bound = max(1, data.nbytes//16 * max(
            h.scores if multi_label or h.kind == 2 else 1 for h in self.heads))
        limit = min(bound, int(max_det)) if max_det is not None else bound
        if limit <= 0:
            raise ValueError("max_det must be positive")
        topk = bound if pre_nms_topk is None else min(bound, int(pre_nms_topk))
        if topk <= 0:
            raise ValueError("pre_nms_topk must be positive")
        limit = min(limit, topk)
        out = np.empty((limit, 9), np.float32)
        n = self._fn(data.ctypes.data, data.nbytes, self.heads, len(self.heads),
                     confidence, iou, multi_label, class_agnostic, topk, limit, out.ctypes.data)
        if n < 0:
            raise ValueError(f"Invalid compact stream or native decode failure ({n})")
        return out[:n]
