"""Run the two-class ResNet-18 classification demo on KV260."""
import argparse
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

RUNTIME_DIR = Path(__file__).resolve().parent
ROOT = RUNTIME_DIR.parent
sys.path.insert(0, str(RUNTIME_DIR))

from anf_runtime import ANFGraphRunner
from bench import resolve_bitstream


def render_truecolor_preview(img_bgr: np.ndarray, width: int = 0) -> str:
    term_w = shutil.get_terminal_size(fallback=(80, 24)).columns
    cols = width if width > 0 else max(24, min(term_w - 2, 44))
    h, w = img_bgr.shape[:2]
    px_h = max(2, int(round(cols * (h / float(w)))))
    if px_h % 2 == 1:
        px_h += 1
    small = cv2.resize(img_bgr, (cols, px_h), interpolation=cv2.INTER_AREA)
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


def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0 - 0.3738) / 0.3240
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "images/example.jpg")
    parser.add_argument("--model", type=Path, default=ROOT / "models/resnet18")
    parser.add_argument("--bit", type=str, default=None, help="Optional bitstream path")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--save-input", type=Path)
    parser.add_argument("--preview", dest="preview", action="store_true", default=True,
                        help="Show 24-bit TrueColor terminal preview (default: on)")
    parser.add_argument("--no-preview", dest="preview", action="store_false",
                        help="Disable terminal image preview")
    parser.add_argument("--preview-width", type=int, default=0,
                        help="Terminal preview width in columns (0 = auto)")
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")

    img = cv2.imread(str(args.image))
    if img is None:
        raise ValueError(f"Cannot read image: {args.image}")
    x = preprocess(img)
    if args.save_input:
        np.save(args.save_input, x)
        return

    bit = resolve_bitstream(RUNTIME_DIR, args.bit)
    bundle = args.model.resolve()
    with ANFGraphRunner(str(bit)) as runner:
        runner.load_bundle(str(bundle))
        runner.infer(x)  # warmup
        hw = []
        start = time.perf_counter()
        for _ in range(args.iters):
            output, perf = runner.infer(x)
            hw.append(perf["hw_us"] / 1000.0)
        wall = (time.perf_counter() - start) * 1000.0 / args.iters
        scores = np.asarray(output).reshape(2).copy()

    labels = ("healthy", "tumor")
    if args.preview:
        print(render_truecolor_preview(img, args.preview_width))
    print(f"Bitstream: {bit.name} | Image: {args.image.name}")
    print("INT8 scores:", dict(zip(labels, map(int, scores))))
    print("Prediction:", labels[int(scores.argmax())])
    print(f"Iterations: {args.iters} | HW: {np.mean(hw):.3f} ms ({1000.0/np.mean(hw):.1f} FPS) | Wall: {wall:.3f} ms ({1000.0/wall:.1f} FPS)")
    ref_in = bundle / "input_nchw.npy"
    if ref_in.is_file() and np.array_equal(x, np.load(ref_in)):
        np.testing.assert_array_equal(scores, np.fromfile(bundle / "golden.bin", dtype=np.int8))
        print("Calibration image: hardware matches compiler golden output (0 mismatches).")


if __name__ == "__main__":
    main()
