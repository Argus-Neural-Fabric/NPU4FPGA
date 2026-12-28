"""Regression tests for compact records, independent of PYNQ or a live FPGA."""
import os
from contextlib import redirect_stdout
from io import StringIO
import struct
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from anf_runtime import ANFGraphRunner, CompatError, REG_COMPACT_STATUS, REG_COMPACT_THRESHOLD
from compact import CompactDecoder
import bench


def record(mode, x, y, data, anchor=0):
    header = struct.pack("<I", (mode << 30) | (anchor << 20) | (x << 10) | y)
    body = np.asarray(data, dtype=np.int8).tobytes()
    raw = header.ljust(16 if mode == 1 else 4, b"\0") + body
    return np.frombuffer(raw.ljust((len(raw)+15)//16*16, b"\0"), np.uint8)


def decoder(kind, mode, n, p, size, config):
    meta = {"kind": kind, "mode": mode, "scores": n, "payload": p,
            "record_bytes": size,
            "branches": [{"name": "p3", "scale": .125, "shape": [1, n, 8, 8]}]}
    manifest = {"compact": {"format": 1, "heads": [meta]}}
    return CompactDecoder(manifest, {"p3": config}, os.getenv("ANF_POSTPROC_LIBRARY"))


class CompactTests(unittest.TestCase):
    def test_peak_per_class(self):
        fn = decoder("centerpoint", 0, 3, 8, 16, {"grid": [0, 0, 1, 1]})
        p = [0]*7 + [8]
        data = np.concatenate([record(0, 1, 0, [20, 15, -10]+p),
                               record(0, 2, 0, [25, -10, -10]+p)])
        out = fn(data, .5, .4)
        np.testing.assert_array_equal(out[:, [0, 8]], [[2, 0], [1, 1]])
        self.assertEqual(fn(data[:0], .5, .4).shape, (0, 9))
        with self.assertRaises(ValueError):
            fn(data[:-1], .5, .4)

    def test_dfl_payload_and_classes(self):
        fn = decoder("dfl", 1, 80, 64, 160, {"stride": 8})
        data = record(1, 2, 3, [20, 15]+[-100]*78+[0]*64)
        out = fn(data, .5, .4, multi_label=True)
        np.testing.assert_array_equal(out[:, 8], [0, 1])
        np.testing.assert_allclose(out[0, :5], [20, 28, 0, 120, 120])
        self.assertEqual(len(fn(data, .5, .4)), 1)
        self.assertEqual(len(fn(data, .5, .4, multi_label=True, class_agnostic=True)), 1)
        self.assertEqual(len(fn(data, .5, .4, multi_label=True, pre_nms_topk=1)), 1)
        with self.assertRaises(ValueError):
            fn(data[:-16], .5, .4)

    def test_yolo_confidence_and_nms(self):
        fn = decoder("yolov5", 0, 3, 6, 16, {"stride": 8, "anchors": [[10, 13]]*3})
        data = np.concatenate([record(0, 1, 1, [0, 0, 0, 0, 20, score], i)
                               for i, score in enumerate([20, 15, -20])])
        self.assertEqual(len(fn(data, .35, 1.)), 2)
        out = fn(data, .35, .45)
        self.assertEqual(len(out), 1)
        np.testing.assert_allclose(out[0, :5], [12, 12, 0, 10, 13])
        self.assertEqual(len(fn(data, .95, .45)), 0)

    def test_native_record_size_validation(self):
        fn = decoder("dfl", 1, 80, 64, 160, {"stride": 8})
        data = record(1, 2, 3, [20] + [-100]*79 + [0]*64)
        for size in (16, 17, 176, -16, 0):
            # Bypass the Python constructor checks, as an external C caller can.
            fn.heads[0].bytes = size
            with self.assertRaisesRegex(ValueError, "failure .*(-3)"):
                fn(data, .5, .4)

    def test_yolo_branch_name_checked_before_config_lookup(self):
        head = {"kind": "yolov5", "branches": [{"name": "output0"}]}
        with self.assertRaisesRegex(ValueError, "p3.*p4.*p5"):
            CompactDecoder({"compact": {"format": 1, "heads": [head]}}, {})

    def test_compact_bench_without_dense_references(self):
        runner = Mock()
        runner.manifest = {"compact": {"format": 1}}
        runner.get_input_buffer.return_value = (np.zeros(16, np.int8), 0)
        perf = dict.fromkeys(("hw_us", "wall_us", "input_us", "execute_us", "output_us",
                              "total", "gemm", "dma", "overlap", "idle_gap", "ifetch_beats"), 1)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp)
            np.save(folder / "input_nchw.npy", np.zeros((1, 1, 1, 1), np.float32))
            np.save(folder / "sample_input.npy", np.zeros(16, np.int8))
            for size in (0, 16):
                raw = np.full(size, 255, np.uint8)
                raw.tofile(folder / "golden.bin")
                runner.infer.return_value = (raw.copy(), dict(perf, candidate_bytes=size))
                runner.read_raw_output_span.return_value = raw.view(np.int8)
                for mode in ("zero_copy", "int8_nhwc16", "fp32_nchw"):
                    report = bench.test_model(runner, folder, 1, True, input_mode=mode)
                    self.assertEqual(set(report), {"SERIAL", "OVERLAP"})
                    self.assertEqual(report["OVERLAP"]["candidate_bytes"], size)
            runner.infer.return_value[0][0] = 0
            with self.assertRaisesRegex(RuntimeError, "mismatches=1"):
                bench.test_model(runner, folder, 1, True)

    def test_legacy_bitstream_cannot_run_compact(self):
        runner = object.__new__(ANFGraphRunner)
        runner._locked = False
        runner.mmio = Mock()
        runner.mmio.read.return_value = 0
        runner.ignore_compat = True
        runner.hw_capabilities = []
        runner.hw_info = {"legacy_v1_0": True}
        runner.hw_version = (1, 0, 0)
        runner.hw_isa_compat = (1, 0, 0)
        manifest = {"layout": "nhwc16", "isa": "ANF-ISA-v1", "compact": {"format": 1}}
        with TemporaryDirectory() as folder:
            (Path(folder) / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(CompatError, "ST_COMPACT"):
                runner.load_bundle(folder)

    def test_status_and_threshold(self):
        runner = object.__new__(ANFGraphRunner)
        runner._locked = False
        runner.mmio = Mock()
        runner.mmio.read.return_value = 0
        runner.cma_buf = np.zeros(128, np.uint8)
        runner.manifest = {"outputs": [{"ddr_offset": 16, "size_bytes": 32}],
                           "compact": {"heads": [{"branches": [{"scale": .125}]}]}}
        runner.set_compact_thresholds(.5)
        runner.mmio.write.assert_called_with(REG_COMPACT_THRESHOLD, 0x1ff)
        runner.mmio.read.return_value = 1
        view = runner._compact_view()
        self.assertTrue(np.shares_memory(view, runner.cma_buf))
        self.assertEqual(view.size, 16)
        runner.mmio.read.assert_called_with(REG_COMPACT_STATUS)
        for bad in (0x80000000, 3):
            runner.mmio.read.return_value = bad
            with self.assertRaises(RuntimeError):
                runner._compact_view()


if __name__ == "__main__":
    unittest.main()
