#!/usr/bin/env python3
"""Anti-drift verifier ensuring compat.json stays synchronized across RTL, Tcl, and Runtime.

Usage:
    python3 scripts/check_compat.py              # Verify Phase 2 active targets (RTL/Tcl/Runtime)
    python3 scripts/check_compat.py --strict-all # Also require compiler core/CLI version parity
"""
import argparse
import json
import re
import sys
from pathlib import Path


def parse_semver(s: str) -> tuple:
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)$", s.strip())
    if not m:
        raise ValueError(f"Expected X.Y.Z SemVer in compat.json, got {s!r}")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def fail(errors: list, msg: str) -> None:
    errors.append(msg)


def check_rtl_version_pkg(root: Path, compat: dict, errors: list) -> None:
    p = root / "hw/rtl/pkg/anf_version_pkg.sv"
    if not p.is_file():
        fail(errors, f"Missing {p}")
        return
    txt = p.read_text(encoding="utf-8")

    hw_maj, hw_min, hw_pat = parse_semver(compat["contracts"]["hw_abi"]["current"])
    sig_hex = int(compat["contracts"]["hw_abi"]["signature_hex"], 16)
    isa = compat["contracts"]["isa"]

    def expect_int(name: str, expected: int) -> None:
        m = re.search(rf"localparam\s+logic\s*\[[^\]]+\]\s+{name}\s*=\s*(\d+)'d(\d+)\s*;", txt)
        if not m:
            fail(errors, f"anf_version_pkg.sv: missing decimal localparam {name}")
            return
        got = int(m.group(2))
        if got != expected:
            fail(errors, f"anf_version_pkg.sv: {name}={got}, expected {expected} (from compat.json)")

    def expect_hex(name: str, expected: int) -> None:
        m = re.search(rf"localparam\s+logic\s*\[[^\]]+\]\s+{name}\s*=\s*32'h([0-9a-fA-F_]+)\s*;", txt)
        if not m:
            fail(errors, f"anf_version_pkg.sv: missing hex localparam {name}")
            return
        got = int(m.group(1).replace("_", ""), 16)
        if got != expected:
            fail(errors, f"anf_version_pkg.sv: {name}=0x{got:08x}, expected 0x{expected:08x} (from compat.json)")

    expect_hex("ANF_HW_SIGNATURE", sig_hex)
    expect_int("ANF_HW_VER_MAJOR", hw_maj)
    expect_int("ANF_HW_VER_MINOR", hw_min)
    expect_int("ANF_HW_VER_PATCH", hw_pat)
    expect_int("ANF_ISA_VER_MAJOR", int(isa["major"]))
    expect_int("ANF_ISA_VER_MINOR", int(isa["minor"]))
    expect_int("ANF_ISA_MIN_SW_MINOR", int(isa["min_sw_minor"]))

    sv_cap_names = {
        "CAPS_VALID": "ANF_CAP_VALID",
        "DUAL_ACT_BANK": "ANF_CAP_DUAL_ACT_BANK",
        "DYN_LUT_8PAGE": "ANF_CAP_DYN_LUT_8PAGE",
        "DUAL_HP": "ANF_CAP_DUAL_HP",
        "MMCM_CLK": "ANF_CAP_MMCM_CLK",
        "TIMING_300MHZ_ARCH": "ANF_CAP_TIMING_300MHZ",
        "ST_COMPACT": "ANF_CAP_ST_COMPACT",
    }
    for cname, bit in compat["hw_capabilities"].items():
        sv_name = sv_cap_names.get(cname)
        if not sv_name:
            fail(errors, f"check_compat.py: unmapped capability {cname!r}")
            continue
        expect_hex(sv_name, 1 << int(bit))


def check_runtime(root: Path, compat: dict, errors: list) -> None:
    p = root / "runtime/anf_runtime.py"
    if not p.is_file():
        fail(errors, f"Missing {p}")
        return
    txt = p.read_text(encoding="utf-8")

    exp_rt_ver = compat["components"]["runtime"]["version"]
    exp_sig = int(compat["contracts"]["hw_abi"]["signature_hex"], 16)
    exp_min = parse_semver(compat["contracts"]["hw_abi"]["runtime_min"])
    exp_max = parse_semver(compat["contracts"]["hw_abi"]["runtime_max"])
    exp_isa_maj = int(compat["contracts"]["isa"]["major"])
    exp_isa_min = int(compat["contracts"]["isa"]["minor"])

    m = re.search(r'^RUNTIME_VERSION\s*=\s*"([^"]+)"', txt, re.M)
    if not m or m.group(1) != exp_rt_ver:
        fail(errors, f"anf_runtime.py: RUNTIME_VERSION={m.group(1) if m else None!r}, expected {exp_rt_ver!r}")

    m = re.search(r"^HW_SIGNATURE\s*=\s*(0x[0-9a-fA-F]+)", txt, re.M)
    if not m or int(m.group(1), 16) != exp_sig:
        fail(errors, f"anf_runtime.py: HW_SIGNATURE mismatch vs compat.json 0x{exp_sig:08x}")

    for name, exp in (("HW_ABI_MIN", exp_min), ("HW_ABI_MAX", exp_max)):
        m = re.search(rf"^{name}\s*=\s*\((\d+),\s*(\d+),\s*(\d+)\)", txt, re.M)
        if not m:
            fail(errors, f"anf_runtime.py: missing {name}")
        else:
            got = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if got != exp:
                fail(errors, f"anf_runtime.py: {name}={got}, expected {exp}")

    for name, exp in (("ISA_MAJOR", exp_isa_maj), ("ISA_MINOR_MIN", exp_isa_min)):
        m = re.search(rf"^{name}\s*=\s*(\d+)", txt, re.M)
        if not m or int(m.group(1)) != exp:
            fail(errors, f"anf_runtime.py: {name}={m.group(1) if m else None}, expected {exp}")

    cap_block = re.search(r"^CAP_BITS\s*=\s*\{([^}]+)\}", txt, re.M)
    if not cap_block:
        fail(errors, "anf_runtime.py: missing CAP_BITS dict")
    else:
        got_caps = {k: int(v) for k, v in re.findall(r'"([^"]+)"\s*:\s*(\d+)', cap_block.group(1))}
        if got_caps != compat["hw_capabilities"]:
            fail(errors, f"anf_runtime.py: CAP_BITS={got_caps} != compat.json {compat['hw_capabilities']}")


def check_build_tcl(root: Path, errors: list) -> None:
    tcl = root / "hw/fpga/kv260/tcl/build_kv260.tcl"
    rtl_tcl = root / "hw/fpga/kv260/tcl/rtl.tcl"
    for p in (tcl, rtl_tcl):
        if not p.is_file():
            fail(errors, f"Missing {p}")
            return
    tcl_txt = tcl.read_text(encoding="utf-8")
    rtl_txt = rtl_tcl.read_text(encoding="utf-8")
    if "pkg/anf_version_pkg.sv" not in rtl_txt:
        fail(errors, "rtl.tcl: missing pkg/anf_version_pkg.sv")
    for token in ("compat.json", "CONFIG.BUILD_GIT_HI", "CONFIG.BUILD_GIT_LO", "CONFIG.BUILD_FREQ_MHZ", "hw_manifest.json"):
        if token not in tcl_txt:
            fail(errors, f"build_kv260.tcl: missing required fingerprint token {token!r}")


def check_compiler(root: Path, compat: dict, strict_all: bool, errors: list, notes: list) -> None:
    cmake = root / "compiler/core/CMakeLists.txt"
    ver_hpp = root / "compiler/core/include/anf/version.hpp"
    tgt = root / "compiler/core/src/target_kv260.cpp"
    go_compat = root / "compiler/cli/internal/compat/compat.go"

    exp_core = compat["components"]["compiler_core"]["version"]
    exp_cli = compat["components"]["compiler_cli"]["version"]
    exp_schema = int(compat["contracts"]["core_schema"]["current"])
    exp_bschema = int(compat["contracts"]["bundle_schema"]["current"])
    exp_qpschema = int(compat["contracts"]["quant_profile_schema"]["current"])
    exp_qrschema = int(compat["contracts"]["quant_report_schema"]["current"])
    exp_isa_maj = int(compat["contracts"]["isa"]["major"])
    exp_isa_min = int(compat["contracts"]["isa"]["minor"])
    exp_hw_min = compat["contracts"]["hw_abi"]["runtime_min"]
    exp_hw_max = compat["contracts"]["hw_abi"]["runtime_max"]
    exp_hw_cur = compat["contracts"]["hw_abi"]["current"]
    pending = bool(compat["components"]["compiler_core"].get("enforced_in_phase3", False))

    def report(msg: str) -> None:
        if strict_all or not pending:
            fail(errors, msg)
        else:
            notes.append(f"[Phase 3 pending] {msg}")

    if cmake.is_file():
        m = re.search(r"project\(anf_cc\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake.read_text(encoding="utf-8"))
        if not m or m.group(1) != exp_core:
            report(f"CMakeLists.txt: project VERSION={m.group(1) if m else None!r}, expected {exp_core!r}")
    else:
        fail(errors, f"Missing {cmake}")

    if ver_hpp.is_file():
        htxt = ver_hpp.read_text(encoding="utf-8")
        str_checks = {
            "kCoreVersion": exp_core,
            "kHwAbiCurrent": exp_hw_cur,
            "kHwAbiMin": exp_hw_min,
            "kHwAbiMax": exp_hw_max,
        }
        for name, exp in str_checks.items():
            m = re.search(rf'{name}\s*=\s*"([^"]+)"', htxt)
            if not m or m.group(1) != exp:
                report(f"version.hpp: {name}={m.group(1) if m else None!r}, expected {exp!r}")
        int_checks = {
            "kCoreSchemaVersion": exp_schema,
            "kBundleSchemaVersion": exp_bschema,
            "kQuantProfileSchemaVersion": exp_qpschema,
            "kQuantReportSchemaVersion": exp_qrschema,
            "kIsaMajor": exp_isa_maj,
            "kIsaMinor": exp_isa_min,
        }
        for name, exp in int_checks.items():
            m = re.search(rf"{name}\s*=\s*(\d+);", htxt)
            if not m or int(m.group(1)) != exp:
                report(f"version.hpp: {name}={m.group(1) if m else None}, expected {exp}")
    else:
        report(f"Missing {ver_hpp}")

    if tgt.is_file():
        txt = tgt.read_text(encoding="utf-8")
        if 'version::kCoreVersion' not in txt:
            m = re.search(r'doc\.set\("core_version",\s*"([^"]+)"\)', txt)
            if not m or m.group(1) != exp_core:
                report(f"target_kv260.cpp: core_version={m.group(1) if m else None!r}, expected {exp_core!r}")
        if 'version::kCoreSchemaVersion' not in txt:
            m2 = re.search(r'doc\.set\("schema_version",\s*(\d+)\)', txt)
            if not m2 or int(m2.group(1)) != exp_schema:
                report(f"target_kv260.cpp: schema_version={m2.group(1) if m2 else None}, expected {exp_schema}")

    if go_compat.is_file():
        gtxt = go_compat.read_text(encoding="utf-8")
        gstr = {
            "FrontendVersion": exp_cli,
            "HWAbiMin": exp_hw_min,
            "HWAbiMax": exp_hw_max,
        }
        for name, exp in gstr.items():
            m = re.search(rf'{name}\s*=\s*"([^"]+)"', gtxt)
            if not m or m.group(1) != exp:
                report(f"compat.go: {name}={m.group(1) if m else None!r}, expected {exp!r}")
        gint = {
            "CoreSchemaMin": int(compat["contracts"]["core_schema"]["min"]),
            "CoreSchemaMax": int(compat["contracts"]["core_schema"]["max"]),
            "BundleSchemaMin": int(compat["contracts"]["bundle_schema"]["min"]),
            "BundleSchemaMax": int(compat["contracts"]["bundle_schema"]["max"]),
            "QuantProfileSchemaMin": int(compat["contracts"]["quant_profile_schema"]["min"]),
            "QuantProfileSchemaMax": int(compat["contracts"]["quant_profile_schema"]["max"]),
            "QuantReportSchemaMin": int(compat["contracts"]["quant_report_schema"]["min"]),
            "QuantReportSchemaMax": int(compat["contracts"]["quant_report_schema"]["max"]),
            "ISAMajor": exp_isa_maj,
            "ISAMinorMin": exp_isa_min,
        }
        for name, exp in gint.items():
            m = re.search(rf"{name}\s*=\s*(\d+)", gtxt)
            if not m or int(m.group(1)) != exp:
                report(f"compat.go: {name}={m.group(1) if m else None}, expected {exp}")
    else:
        report(f"Missing {go_compat}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--strict-all", action="store_true", help="Fail on pending Phase 3 compiler version drift too")
    args = ap.parse_args()

    compat_path = args.root / "compat.json"
    if not compat_path.is_file():
        print(f"FAIL: missing {compat_path}", file=sys.stderr)
        return 1
    compat = json.loads(compat_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    notes: list[str] = []
    check_rtl_version_pkg(args.root, compat, errors)
    check_runtime(args.root, compat, errors)
    check_build_tcl(args.root, errors)
    check_compiler(args.root, compat, args.strict_all, errors, notes)

    for n in notes:
        print(f"INFO: {n}")
    if errors:
        print("COMPAT DRIFT DETECTED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"OK: compat.json (release v{compat['release_version']}) synchronized across all checked targets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
