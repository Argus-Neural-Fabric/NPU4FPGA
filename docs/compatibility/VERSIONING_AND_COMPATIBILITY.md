# Version Compatibility & Hardware Fingerprint Specification

**English** · [简体中文](VERSIONING_AND_COMPATIBILITY.zh-CN.md) · [Back to README](../../README.md) · [RTL Guide](../../hw/rtl/README.md)

This document defines how **NPU4FPGA** tracks SemVer versions, enforces `min <= ver <= max` compatibility checks across software and hardware, embeds tamper-evident build fingerprints into FPGA bitstreams, and prevents version drift across releases.

---

## 1. Design Principle: Decouple Release SemVer from Interface Contracts

Instead of locking every component to the repository release tag, NPU4FPGA separates **product release version** (e.g., `v1.1.0`) from **five independent interface contracts**:

| Contract | Producer → Consumer | Enforcement |
| --- | --- | --- |
| **Core-CLI Schema (`core_schema`)** | `anf-cc` → `anf` (Go frontend) | Handshake check in `anf` (`compat.Analyze()`) |
| **Quant Profile Schema (`quant_profile_schema`)** | `anf-cc` → `anf` / `anf-cc` | Range check in `compat.Analyze()` (blocks pre-quant legacy `v1.1.0` `anf-cc` reporting `0`) |
| **Quant Report Schema (`quant_report_schema`)** | `anf-cc` → `anf` (`quantreport`) | Range check in `compat.Analyze()` and `quantreport.LoadReport()` |
| **Bundle Schema & ISA (`bundle_schema`, `isa`)** | `anf-cc` → `ANF-Runner` / HW | Range check (`min_hw_version <= hw_ver <= max_hw_version`) + ISA major/minor + required capability bits |
| **Hardware ABI (`hw_abi`)** | PL RTL CSRs (`0x1C`, `0x24..0x34`) → `ANF-Runner` | Range check (`HW_ABI_MIN <= csr_ver <= HW_ABI_MAX`) + `hw_manifest.json` cross-verification |

> **Pre-release `next` compatibility note:** While `next` remains at version `1.1.0` ahead of the next release tag, `anf` relies on `quant_profile_schema` and `quant_report_schema` handshake validation to reject older `v1.1.0` `anf-cc` binaries lacking the quantization engine.

The repository root [`compat.json`](../../compat.json) is the **Single Source of Truth** for all contracts, capability bit positions, and component versions.

---

## 2. Gate Policy & `--ignore-compat` Escape Hatch

All runtime and offline checks enforce one consistent rule:

- **Cross-Major mismatch** (e.g., HW `2.0.0` vs runtime `1.x`, or `ANF-ISA-v2` vs `v1`): **hard fail** (`CompatError`).
- **Minor out of range** (e.g., HW `1.2.0` vs runtime max `1.1.999`, or bundle `min_hw_version: "1.1"` on legacy `1.0.0` HW): **hard fail** (`CompatError`).
- **Patch difference** within the same `(major, minor)`: **allowed**.
- **Missing required capability bit** (e.g., bundle declares `required_capabilities: ["DYN_LUT_8PAGE"]` on hardware lacking bit 2): **hard fail** (`CompatError`).
- **Escape hatch (`--ignore-compat`)**: `runtime/bench.py --ignore-compat` (or `ANFGraphRunner(..., ignore_compat=True)`) bypasses compatibility rejections for R&D debugging while emitting loud `RuntimeWarning` and `stderr` diagnostics (`[COMPAT WARNING --ignore-compat] ...`).

Legacy **v1.0.0** bitstreams return `0x0001_0000` on `0x24` and `0x0000_0000` on `0x28..0x34` (`CAPS_VALID == 0`). Runtime detects `legacy_v1_0 = True` automatically and remains compatible with v1.0 bundles.

---

## 3. Hardware Fingerprint CSR Register Map (`0x1C`, `0x24..0x34`)

Defined in [`hw/rtl/pkg/anf_version_pkg.sv`](../../hw/rtl/pkg/anf_version_pkg.sv) and served read-only by [`hw/rtl/frontend/npu_ctrl_csr.sv`](../../hw/rtl/frontend/npu_ctrl_csr.sv) with zero impact on the 300 MHz datapath:

| Offset | Name | Encoding | v1.1.0 Default (Sim) |
| --- | --- | --- | --- |
| `0x1C` | `REG_SIGNATURE` | Static ASCII magic `"ANF1"` | `0x414E_4631` |
| `0x24` | `REG_HW_VERSION` | `[31:16]=MAJOR`, `[15:8]=MINOR`, `[7:0]=PATCH` | `0x0001_0100` |
| `0x28` | `REG_ABI_CAPS` | 32-bit capability bitmask (see below) | `0x0000_006F` |
| `0x2C` | `REG_ISA_COMPAT` | `[31:16]=ISA_MAJOR`, `[15:8]=ISA_MINOR`, `[7:0]=MIN_SW_MINOR` | `0x0001_0000` |
| `0x30` | `REG_BUILD_GIT` | 32-bit Git short SHA (`{BUILD_GIT_HI[15:0], BUILD_GIT_LO[15:0]}`) | `0x0000_0000` |
| `0x34` | `REG_BUILD_META` | `[31:16]=FREQ_MHZ`, `[15:8]=BOARD_ID` (`1`=KV260), `[1]=USE_MMCM`, `[0]=DUAL_HP` | `0x00FA_0101` |

### Capability Bitmask (`REG_ABI_CAPS`, `0x28`)

| Bit | Name | Mask | Meaning |
| ---: | --- | --- | --- |
| 0 | `CAPS_VALID` | `0x0000_0001` | `1` if fingerprint CSRs `0x28..0x34` are implemented (`0` on legacy v1.0) |
| 1 | `DUAL_ACT_BANK` | `0x0000_0002` | Dual 512 KiB 4-SubBank TDP activation URAM banks |
| 2 | `DYN_LUT_8PAGE` | `0x0000_0004` | Dynamic 8-page activation LUT reload support |
| 3 | `DUAL_HP` | `0x0000_0008` | Build-time dual AXI HP ports (`HP0` read + `HP1` write) |
| 4 | `MMCM_CLK` | `0x0000_0010` | Build-time MMCM (`clk_wiz`) clock generation |
| 5 | `TIMING_300MHZ_ARCH` | `0x0000_0020` | 3-cycle ACT read demux / 300 MHz timing-closed RTL architecture |
| 6 | `ST_COMPACT` | `0x0000_0040` | Candidate writeback with ST suboperation 3 |

The 300 MHz dual-HP MMCM build reports `0x7F`. Check capability bits even when both sides report ABI 1.1.0. The runner rejects compact bundles on hardware without bit 6 even with `--ignore-compat`. In the TUI, pending means the output bundle or manifest is unavailable. Run `anf compat --bundle PATH --hw-manifest FILE` once both artifacts exist.

---

## 4. Companion `hw_manifest.json`

[`hw/fpga/kv260/tcl/build_kv260.tcl`](../../hw/fpga/kv260/tcl/build_kv260.tcl) parses `compat.json`, captures `git rev-parse --short=8 HEAD` and dirty state, injects `BUILD_GIT_HI`, `BUILD_GIT_LO`, `BUILD_FREQ_MHZ`, `BUILD_BOARD_ID`, `BUILD_DUAL_HP`, and `BUILD_USE_MMCM` into `npu_0`, and exports `<bit_stem>.hw_manifest.json` alongside `.bit` and `.hwh` with SHA-256 checksums.

`runtime/bench.py --check` uses this file for offline compatibility verification without programming the FPGA. At runtime, `ANFGraphRunner` cross-checks `hw_manifest.json` against live CSR readback (`0x24..0x30`) and flags any mismatch.

---

## 5. Four-Layer Anti-Drift Mechanism

To ensure hardware fingerprints and version contracts are never forgotten during future development:

1. **Single Source of Truth**: [`compat.json`](../../compat.json) centralizes versions, ranges, and capability bits.
2. **Build-Time Automatic Injection**: `build_kv260.tcl` aborts if `compat.json` is missing and always injects CSR parameters and emits `hw_manifest.json`.
3. **Automated Test & CI Gates**:
   - UVM [`anf_smoke_test`](../../verif/uvm/anf_tests.svh) asserts all 6 read-only CSRs (`0x1C`, `0x24..0x34`) against `anf_version_pkg.sv`.
   - [`scripts/check_compat.py`](../../scripts/check_compat.py) verifies exact parity across `compat.json`, `anf_version_pkg.sv`, `rtl.tcl`, `build_kv260.tcl`, `runtime/anf_runtime.py`, and compiler version headers (`--strict-all` enforces all compiler and quantization schema files).
   - [`runtime/test_compat.py`](../../runtime/test_compat.py) tests legacy v1.0 fallback, range gates, cross-major/minor rejections, capability checks, manifest-vs-CSR cross-checks, and `--ignore-compat`.
4. **Runtime & Offline Cross-Check**: `ANFGraphRunner` and `bench.py --check` verify bundle, manifest, and live CSR agreement before executing workloads.

### Quick Verification Commands

```bash
python3 scripts/check_compat.py --strict-all
python3 -m unittest -v runtime/test_compat.py
./runtime/run.sh --bit hw/anf_npu_dualhp_300mhz.bit <model> --check
```
