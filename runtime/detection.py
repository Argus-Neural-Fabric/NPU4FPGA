"""Run YOLOv5s CrowdHuman person detection end-to-end on KV260."""
import argparse
from pathlib import Path
import shutil
import sys
import time

import numpy as np

RUNTIME_DIR = Path(__file__).resolve().parent
ROOT = RUNTIME_DIR.parent
sys.path.insert(0, str(RUNTIME_DIR))

from anf_runtime import ANFGraphRunner
from bench import resolve_bitstream

STRIDES = (8.0, 16.0, 32.0)
ANCHORS = (
    np.array([[10.0, 13.0], [16.0, 30.0], [33.0, 23.0]], dtype=np.float32),
    np.array([[30.0, 61.0], [62.0, 45.0], [59.0, 119.0]], dtype=np.float32),
    np.array([[116.0, 90.0], [156.0, 198.0], [373.0, 326.0]], dtype=np.float32),
)
HEAD_NAMES = ("p3", "p4", "p5")
CLASS_NAMES = ("person",)

# Distinct bright BGR colors for matching boxes between TUI preview and text list
PALETTE_BGR = (
    (60, 255, 60),    # neon green
    (255, 220, 40),   # bright cyan
    (50, 220, 255),   # bright yellow
    (255, 110, 255),  # magenta
    (80, 150, 255),   # orange
    (180, 255, 120),  # mint
)


def box_color_bgr(idx: int) -> tuple[int, int, int]:
    return PALETTE_BGR[idx % len(PALETTE_BGR)]


def letterbox(img: np.ndarray, size: int = 640):
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    x = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    return x, r, (left, top)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thr]
    return keep


def decode_yolov5(
    heads: dict[str, np.ndarray],
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    conf_thr: float,
    iou_thr: float,
):
    all_boxes = []
    all_scores = []
    all_cls = []
    no = 5 + len(CLASS_NAMES)
    for name, stride, anc in zip(HEAD_NAMES, STRIDES, ANCHORS):
        feat = np.asarray(heads[name], dtype=np.float32)
        _, _, gh, gw = feat.shape
        pred = feat.reshape(1, 3, no, gh, gw).transpose(0, 1, 3, 4, 2)[0]
        pred = sigmoid(pred)
        obj = pred[..., 4]
        cls_p = pred[..., 5:]
        cls_id = cls_p.argmax(axis=-1)
        scores = obj * cls_p.max(axis=-1)
        mask = scores >= conf_thr
        if not np.any(mask):
            continue
        ai, gy, gx = np.nonzero(mask)
        sel = pred[ai, gy, gx]
        cx = (sel[:, 0] * 2.0 - 0.5 + gx.astype(np.float32)) * stride
        cy = (sel[:, 1] * 2.0 - 0.5 + gy.astype(np.float32)) * stride
        bw = (sel[:, 2] * 2.0) ** 2 * anc[ai, 0]
        bh = (sel[:, 3] * 2.0) ** 2 * anc[ai, 1]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        x2 = cx + bw * 0.5
        y2 = cy + bh * 0.5
        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
        all_scores.append(scores[mask])
        all_cls.append(cls_id[mask])

    if not all_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    cls_ids = np.concatenate(all_cls, axis=0)

    keep = nms_boxes(boxes, scores, iou_thr)
    boxes = boxes[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]

    oh, ow = orig_shape
    pad_x, pad_y = pad
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / ratio, 0.0, ow - 1.0)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / ratio, 0.0, oh - 1.0)
    return boxes, scores, cls_ids


def draw_detections(img: np.ndarray, boxes: np.ndarray, scores: np.ndarray, cls_ids: np.ndarray) -> np.ndarray:
    import cv2
    vis = img.copy()
    for i, ((x1, y1, x2, y2), sc, cid) in enumerate(zip(boxes, scores, cls_ids)):
        col = box_color_bgr(i)
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(vis, p1, p2, col, 2)
        label = f"[{i}] {CLASS_NAMES[int(cid)]} {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(p1[1] - 4, th + 4)
        cv2.rectangle(vis, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty + 2), col, -1)
        cv2.putText(vis, label, (p1[0] + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return vis


def render_truecolor_detection(img_bgr: np.ndarray, boxes: np.ndarray, width: int = 0) -> str:
    """Render image with razor-sharp 1px boxes at terminal half-block resolution (2 vertical px/cell)."""
    term_w = shutil.get_terminal_size(fallback=(96, 36)).columns
    cols = width if width > 0 else max(40, min(term_w - 2, 92))
    h, w = img_bgr.shape[:2]
    px_h = max(4, int(round(cols * (h / float(w)))))
    if px_h % 2 == 1:
        px_h += 1
    import cv2
    small = cv2.resize(img_bgr, (cols, px_h), interpolation=cv2.INTER_AREA)

    sx = cols / float(w)
    sy = px_h / float(h)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        p1 = (max(0, min(cols - 1, int(round(x1 * sx)))), max(0, min(px_h - 1, int(round(y1 * sy)))))
        p2 = (max(0, min(cols - 1, int(round(x2 * sx)))), max(0, min(px_h - 1, int(round(y2 * sy)))))
        cv2.rectangle(small, p1, p2, box_color_bgr(i), 1)

    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    lines = []
    for y in range(0, px_h, 2):
        top = rgb[y]
        bot = rgb[y + 1]
        row = "".join(
            f"\x1b[38;2;{t[0]};{t[1]};{t[2]};48;2;{b[0]};{b[1]};{b[2]}m\u2580"
            for t, b in zip(top, bot)
        )
        lines.append(row + "\x1b[0m")
    return "\n".join(lines)


def main():
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "images/crowd.jpg")
    parser.add_argument("--model", type=Path, default=ROOT / "models/yolov5s_crowdhuman_best")
    parser.add_argument("--out", type=Path, default=ROOT / "images/detection_out.jpg")
    parser.add_argument("--bit", type=str, default=None, help="Optional bitstream path")
    parser.add_argument("--conf", type=float, help="Override bundle confidence (dense default 0.35)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    parser.add_argument("--no-save", action="store_true", help="Do not save annotated output image")
    parser.add_argument("--preview", dest="preview", action="store_true", default=True,
                        help="Show 24-bit TrueColor terminal preview (default: on)")
    parser.add_argument("--no-preview", dest="preview", action="store_false",
                        help="Disable terminal image preview")
    parser.add_argument("--preview-width", type=int, default=0,
                        help="Terminal preview width in columns (0 = auto)")
    args = parser.parse_args()
    if args.conf is not None and not 0 < args.conf < 1:
        parser.error("--conf must be between 0 and 1")
    if args.iters < 1:
        parser.error("--iters must be positive")

    img = cv2.imread(str(args.image))
    if img is None:
        raise ValueError(f"Cannot read image: {args.image}")
    x, ratio, pad = letterbox(img, 640)

    bit = resolve_bitstream(RUNTIME_DIR, args.bit)
    bundle = args.model.resolve()
    with ANFGraphRunner(str(bit)) as runner:
        runner.load_bundle(str(bundle))
        decoder = None
        if "compact" in runner.manifest:
            from compact import CompactDecoder
            decoder = CompactDecoder(runner.manifest, {
                k: {"stride": stride, "anchors": a}
                for k, stride, a in zip(HEAD_NAMES, STRIDES, ANCHORS)})
        raw_out, _ = runner.infer(x, dequantize=False, raw_nhwc16=False)
        if decoder is not None:
            raw_out = raw_out.copy()
            if args.conf is not None:
                runner.set_compact_thresholds(args.conf)
        if args.conf is None:
            args.conf = runner.manifest.get("compact", {}).get("confidence", 0.35)
        hw_ms = []
        t0 = time.perf_counter()
        deq_out = None
        for _ in range(args.iters):
            deq_out, perf = runner.infer(x, dequantize=True, raw_nhwc16=False)
            hw_ms.append(perf["hw_us"] / 1000.0)
        wall_ms = (time.perf_counter() - t0) * 1000.0 / args.iters
        if decoder is not None:
            deq_out = deq_out.copy()  # detach before closing the CMA allocation

    t_post0 = time.perf_counter()
    if decoder is None:
        boxes, scores, cls_ids = decode_yolov5(deq_out, img.shape[:2], ratio, pad, args.conf, args.iou)
    else:
        det = decoder(deq_out, args.conf, args.iou)
        half = det[:, 3:5] * .5
        boxes = np.concatenate((det[:, :2] - half, det[:, :2] + half), axis=1)
        for axis in (0, 1):
            boxes[:, axis::2] = np.clip((boxes[:, axis::2] - pad[axis]) / ratio,
                                        0., img.shape[1-axis] - 1.)
        scores, cls_ids = det[:, 7], det[:, 8].astype(np.int64)
    post_ms = (time.perf_counter() - t_post0) * 1000.0

    if args.preview:
        print(render_truecolor_detection(img, boxes, args.preview_width))

    print(f"Bitstream: {bit.name} | Model: {bundle.name} | Image: {args.image.name} ({img.shape[1]}x{img.shape[0]})")
    print(f"Detected: {len(boxes)} person(s) (conf>={args.conf}, iou<={args.iou})")
    for i, ((x1, y1, x2, y2), sc, cid) in enumerate(zip(boxes, scores, cls_ids)):
        b, g, r = box_color_bgr(i)
        swatch = f"\x1b[38;2;{r};{g};{b}m\u25a0\x1b[0m" if args.preview else "*"
        print(f"  {swatch} [{i}] {CLASS_NAMES[int(cid)]} conf={sc:.3f} box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
    mean_hw = float(np.mean(hw_ms))
    print(
        f"Iterations: {args.iters} | HW: {mean_hw:.3f} ms ({1000.0/mean_hw:.1f} FPS) | "
        f"NPU Wall: {wall_ms:.3f} ms ({1000.0/wall_ms:.1f} FPS) | Postproc: {post_ms:.2f} ms"
    )

    if not args.no_save:
        vis = draw_detections(img, boxes, scores, cls_ids)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), vis)
        print(f"Saved annotated result: {args.out}")

    ref_in = bundle / "input_nchw.npy"
    ref_heads = bundle / "golden_heads.npz"
    if ref_in.is_file() and ref_heads.is_file() and np.array_equal(x, np.load(ref_in)):
        if decoder is not None:
            np.testing.assert_array_equal(raw_out, np.fromfile(bundle / "golden.bin", np.uint8))
            print("Calibration image: compact output matches compiler golden.")
            return
        with np.load(ref_heads) as g:
            for k in HEAD_NAMES:
                np.testing.assert_array_equal(raw_out[k], g[k])
        print("Calibration image: hardware matches compiler golden output (0 mismatches across p3/p4/p5).")


if __name__ == "__main__":
    main()
