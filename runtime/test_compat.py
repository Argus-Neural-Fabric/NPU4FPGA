"""Unit tests for runtime SemVer range compatibility gate and CSR fingerprint decoding."""
import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anf_runtime as rt  # noqa: E402


class TestCompatEngine(unittest.TestCase):
    def test_decode_csr_fingerprints(self):
        self.assertEqual(rt.decode_hw_version(0x00010000), (1, 0, 0))
        self.assertEqual(rt.decode_hw_version(0x00010100), (1, 1, 0))
        self.assertEqual(rt.decode_abi_caps(0x00000000), [])
        caps = rt.decode_abi_caps(0x0000003F)
        self.assertIn("CAPS_VALID", caps)
        self.assertIn("DUAL_ACT_BANK", caps)
        self.assertIn("DYN_LUT_8PAGE", caps)
        self.assertIn("DUAL_HP", caps)
        self.assertIn("MMCM_CLK", caps)
        self.assertIn("TIMING_300MHZ_ARCH", caps)
        self.assertEqual(rt.decode_isa_compat(0x00010000), (1, 0, 0))
        meta = rt.decode_build_meta((300 << 16) | (1 << 8) | 0x3)
        self.assertEqual(meta, {"freq_mhz": 300, "board_id": 1, "use_mmcm": True, "dual_hp": True})

    def test_legacy_v1_0_hw_with_v1_0_bundle(self):
        manifest = {"isa": "ANF-ISA-v1", "layout": "nhwc16", "min_hw_version": "1.0"}
        rt.check_bundle_compat(manifest, hw_version=(1, 0, 0), hw_caps=None)

    def test_new_v1_1_hw_with_v1_0_bundle(self):
        manifest = {"isa": "ANF-ISA-v1", "layout": "nhwc16", "min_hw_version": "1.0"}
        rt.check_bundle_compat(manifest, hw_version=(1, 1, 0), hw_caps=rt.decode_abi_caps(0x3F))

    def test_new_v1_1_hw_with_v1_1_bundle(self):
        manifest = {
            "isa": "ANF-ISA-v1",
            "layout": "nhwc16",
            "min_hw_version": "1.1",
            "max_hw_version": "1.1.999",
            "required_capabilities": ["DYN_LUT_8PAGE", "DUAL_ACT_BANK"],
        }
        rt.check_bundle_compat(manifest, hw_version=(1, 1, 0), hw_caps=rt.decode_abi_caps(0x3F))

    def test_legacy_hw_rejects_v1_1_bundle_unless_ignored(self):
        manifest = {"isa": "ANF-ISA-v1", "layout": "nhwc16", "min_hw_version": "1.1"}
        with self.assertRaises(rt.CompatError):
            rt.check_bundle_compat(manifest, hw_version=(1, 0, 0), hw_caps=[])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rt.check_bundle_compat(manifest, hw_version=(1, 0, 0), hw_caps=[], ignore_compat=True)
            self.assertTrue(any("COMPAT WARNING" in str(w.message) for w in caught))

    def test_cross_major_hw_and_bundle_rejected_unless_ignored(self):
        with self.assertRaises(rt.CompatError):
            rt.check_version_range((2, 0, 0), rt.HW_ABI_MIN, rt.HW_ABI_MAX, "HW ABI")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rt.check_version_range((2, 0, 0), rt.HW_ABI_MIN, rt.HW_ABI_MAX, "HW ABI", ignore_compat=True)
            self.assertTrue(any("major version mismatch" in str(w.message) for w in caught))

        manifest_v2 = {"isa": "ANF-ISA-v2", "layout": "nhwc16", "min_hw_version": "2.0"}
        with self.assertRaises(rt.CompatError):
            rt.check_bundle_compat(manifest_v2, hw_version=(1, 1, 0), hw_caps=rt.decode_abi_caps(0x3F))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rt.check_bundle_compat(manifest_v2, hw_version=(1, 1, 0), hw_caps=rt.decode_abi_caps(0x3F), ignore_compat=True)
            self.assertTrue(any("COMPAT WARNING" in str(w.message) for w in caught))

    def test_minor_above_max_rejected_unless_ignored(self):
        with self.assertRaises(rt.CompatError):
            rt.check_version_range((1, 2, 0), rt.HW_ABI_MIN, rt.HW_ABI_MAX, "HW ABI")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rt.check_version_range((1, 2, 0), rt.HW_ABI_MIN, rt.HW_ABI_MAX, "HW ABI", ignore_compat=True)
            self.assertTrue(any("minor version out of range" in str(w.message) for w in caught))

    def test_patch_diff_within_minor_allowed(self):
        rt.check_version_range((1, 1, 4), rt.HW_ABI_MIN, rt.HW_ABI_MAX, "HW ABI")
        manifest = {"isa": "ANF-ISA-v1", "layout": "nhwc16", "min_hw_version": "1.1.0", "max_hw_version": "1.1.9"}
        rt.check_bundle_compat(manifest, hw_version=(1, 1, 2), hw_caps=rt.decode_abi_caps(0x3F))

    def test_hw_manifest_vs_csr_mismatch(self):
        hm = {
            "hw_version": "1.1.0",
            "abi_caps_hex": "0x0000003f",
            "isa_compat_hex": "0x00010000",
            "git_sha": "deadbeef",
        }
        info_ok = {
            "hw_version": "1.1.0",
            "abi_caps_raw": 0x3F,
            "isa_compat_raw": 0x00010000,
            "build_git_raw": 0xDEADBEEF,
        }
        rt.check_hw_manifest_vs_csr(hm, info_ok)

        info_bad = dict(info_ok, build_git_raw=0xCAFEBABE)
        with self.assertRaises(rt.CompatError):
            rt.check_hw_manifest_vs_csr(hm, info_bad)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rt.check_hw_manifest_vs_csr(hm, info_bad, ignore_compat=True)
            self.assertTrue(any("git_sha" in str(w.message) for w in caught))

    def test_missing_required_capability(self):
        manifest = {
            "isa": "ANF-ISA-v1",
            "layout": "nhwc16",
            "min_hw_version": "1.1.0",
            "required_capabilities": ["MMCM_CLK"],
        }
        with self.assertRaises(rt.CompatError):
            rt.check_bundle_compat(manifest, hw_version=(1, 1, 0), hw_caps=["CAPS_VALID", "DUAL_ACT_BANK"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rt.check_bundle_compat(
                manifest, hw_version=(1, 1, 0), hw_caps=["CAPS_VALID", "DUAL_ACT_BANK"], ignore_compat=True
            )
            self.assertTrue(any("MMCM_CLK" in str(w.message) for w in caught))


if __name__ == "__main__":
    unittest.main()
