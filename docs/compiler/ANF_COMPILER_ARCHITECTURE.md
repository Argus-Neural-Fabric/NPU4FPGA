# ANF-Compiler Developer Architecture Guide

**English** · [简体中文](ANF_COMPILER_ARCHITECTURE.zh-CN.md) · [Compiler README](../../compiler/README.md) · [User Manual](ANF_COMPILER_MANUAL.md)

This document is the single source of truth for **ANF-Compiler** internals, cross-layer invariants, the reusable `pkg/workbench` TUI framework, and extension checklists. End-user CLI/TUI workflows live in the [User Manual](ANF_COMPILER_MANUAL.md).

---

## 1. System Boundary & Zero-CGO Two-Process Architecture

`ANF-Compiler` separates heavy numerical/graph compilation from terminal UI, file management, and image preprocessing across two standalone binaries communicating over versioned JSON/NDJSON:

```text
compiler/cli/ (anf, pure Go, CGO_ENABLED=0)
  ├── cmd/anf/             CLI flags, precedence resolution, subcommand dispatch
  ├── pkg/workbench/       Reusable plugin-based TUI shell (also targets ANF Builder)
  ├── internal/config/     Layered JSONC persistent config (.anf/compiler_cfg.json)
  ├── internal/project/    Project manifest, whitelist clean, .history/ & .anfc.zip
  ├── internal/calibprep/  Pure-Go JPG/PNG preprocessing (yolo/imagenet/raw-01/custom)
  ├── internal/quantreport/ QuantReport schema, Diff engine, offline SVG HTML renderer
  ├── internal/coreclient/ Subprocess JSON/NDJSON client + runtime env injection
  ├── internal/compat/     Version & HW ABI handshake analyzer
  ├── internal/i18n/       Embedded & external JSON locale bundles (en-US, zh-CN)
  └── internal/tui/        6-page compiler workbench plugins & modals

           │  stdin/stdout JSON & NDJSON events + env vars
           │  (ANF_CORE_BIN, ANF_THREADS, ANF_OOC, ANF_OOC_MEM_MB)
           ▼

compiler/core/ (anf-cc, zero-dependency C++17)
  ├── onnx_ir              Protobuf wire parser, static shape inference, QDQ import
  ├── quant_engine         Unified PTQ engine, CLE, BC, sensitivity, thread pool, OOC
  ├── quant_cache          L1 FP32 stats/hist cache + L2 prefix hash & checkpoints
  ├── target_registry      TargetBackend / OpLoweringRegistry & TargetSchema JSON
  ├── resnet_pass /        Graph fusion, WP486 packing, URAM bank & strip scheduling
  │   detection_pass
  ├── analyzer /           MACs, DDR, URAM/LUT, 4-queue DAE latency & ANF-ISA VM
  │   vm_interpreter
  └── version.hpp          Mirrors root compat.json (checked by scripts/check_compat.py)
```

### Runtime Environment & Precedence Contracts

| Boundary | Contract |
| --- | --- |
| `ANF_CORE_BIN` | Optional path override for `anf-cc` (discovery order: `--core-bin` → `ANF_CORE_BIN` → sibling dir → `../core/build/` → `PATH`). |
| `ANF_THREADS` | `1..32` explicit worker count; unset or `0` uses `min(16, max(1, hardware_concurrency - 2))` (reserves 2 logical cores of headroom). |
| `ANF_OOC` | `0`/`false`/`off`/`no` disables OOC multi-core parallelism; default `1` (enabled). |
| `ANF_OOC_MEM_MB` | `64..8192` memory budget override for OOC passes; default `512` MB. CLI `--ooc-mem-mb` overrides env when set. |
| Config / Env / CLI precedence | `Builtin Defaults < ~/.anf/compiler_cfg.json < ./.anf/compiler_cfg.json < Environment Variables < CLI Flags` (Go frontend passes unset runtime env vars through to `anf-cc`). |
| Contract single source | Root `compat.json` defines release version, ISA/HW ABI ranges, and capability bits. Run `python3 scripts/check_compat.py --strict-all` after any version/ABI change. |

Runtime execution flags (`ooc_parallel`, `ooc_mem_mb`, `no_cache`) are **never** serialized into `quant_profile.json` and **never** enter incremental cache fingerprints. Toggling them preserves identical artifacts and reuses the same cache.

---

## 2. C++17 Quantization Engine Pipeline & Determinism Invariants

### Multi-Pass Execution Flow

1. **Pass A1 (`calibrate_range`)**: Runs FP32 forward across calibration samples to record per-tensor `min_v`, `max_v`, and `absmax`.
2. **Pass A2 (`calibrate_hist`)**: Runs FP32 forward to populate fixed-bin `uint64_t` absolute histograms (always collected when caching is enabled so switching algorithms later hits L1).
3. **Pass B (Parameter Solve)**: Solves per-channel WP486 `[-127, +127]` weights (`per_channel_minmax` or `per_channel_mse`), activation scales (`minmax`, `percentile`, `entropy`, `mse`, or QDQ/frozen override), `INT32` biases, shifts, and 256-entry LUTs. Independent `EntropyKL`/`MSE` activation solves and `PerChannelMSE` channel loops (`co >= 16`) execute in parallel when OOC is active.
4. **Pass B2 (`bias_correction`)**: Streams up to 16 calibration samples comparing FP32 pre-activation vs quantized accumulator outputs and compensates per-channel mean drift into `bias_i32`.
5. **Pass C (`quantize_eval`)**: Paired FP32 vs hardware-exact INT8 simulation producing `QuantReport` metrics, 32-bin histograms, optional `--dump-outputs` `.npz`, and strided binary boundary checkpoints.
6. **Pass D (`--sensitivity`)**: Single-layer isolation scan measuring output SQNR/cosine impact of quantizing one layer at a time against pure FP32 sample 0.

### Two-Level Incremental Cache (`quant_cache`)

- **Level 1 (FP32 Stats & Histograms)**: Keyed by graph topology/weights, calibration dataset fingerprint, pipeline, CLE toggle, and `histogram_bins`. Switching activation calibration methods or per-layer overrides hits L1 without re-running Pass A1/A2.
- **Level 2 (Cumulative Prefix Hashes & Binary Checkpoints)**: Each op hashes the prior prefix hash plus its own effective quantization policy. On a late-layer override:
  - Full hit (`first_dirty == num_ops`, no `--sensitivity`/`--dump-outputs`): returns cached profile/report immediately.
  - Partial hit: resumes Pass B/B2/C from the largest valid strided checkpoint `ckpt_k <= first_dirty`, reusing upstream INT8/FP32 tensors verbatim.
  - Corrupt cache files fail gracefully back to a clean miss.

### Four Mandatory `0.000E+000` OOC Parallelism Invariants

Any future change to `quant_engine.cpp` **must** preserve these invariants so `OOC=ON` and `OOC=OFF` remain bit-exact (0 ULP):

1. **Deterministic Two-Level Reduction**:
   - `LayerMetricAccum::observe()` accumulates `double` sums into local variables before committing once; `merge_from()` merges per-sample accumulators strictly in sample index order `0..n-1` in **both** OOC and sequential paths.
   - `bias_correction` accumulates per-sample `drift_sums` in independent slots and reduces strictly in `0..bc_samples-1` order in both paths.
   - Pass A1 reduces associative `min`/`max`; Pass A2 reduces exact `uint64_t` histogram bins.
2. **Thread-Local Nested-Pool Guard & Read-Only Sharing**:
   - OOC worker threads enter an RAII `ScopedOOCWorker` setting `thread_local bool g_in_ooc_worker = true`.
   - `ConvThreadPool::parallel_for_rows()` immediately runs single-threaded when `g_in_ooc_worker` is true, preventing nested oversubscription and `api_mu_` contention.
   - Shared maps (`fp_weights_ohwi`, `solved_convs`, `solved_qw_ohwi`, `fp32_all`, `eval_lu`, `bc_lu`) are strictly read-only inside worker closures; progress emission is guarded by `prog_mu`.
3. **Sensitivity Branch-Pruning Boundary Safety**:
   - Pass D (`OOC=ON`) runs sample 0 once in FP32 and caches every tensor into `fp32_all` (including every sub-output `so.name` of multi-output `Split` ops).
   - Each worker starts directly at `oi = target_k`, stores only tainted tensors in thread-local `ov_live`, skips downstream ops whose inputs do not intersect `ov_live`, and erases dead keys **only** from `ov_live`.
   - Network outputs in `qg.output_names` are pinned at `eval_lu = qg.ops.size()` so they are never evicted early.
4. **Memory-Cap Throttling & Safe Fallback**:
   - Pass C accounts for simultaneous FP32 + INT8 residency (`eval_sample_bytes = (sample_peak_bytes * 5 + 3) / 4`) and processes samples `1..n-1` in micro-batch waves of `ooc_eval_workers`.
   - Pass D estimates `fp32_all_bytes` with zero allocation. If `fp32_all_bytes * 4 >= ooc_mem_budget * 3`, it automatically falls back to the low-memory sequential reference loop; otherwise it caps `sens_workers` by `(ooc_mem_budget - fp32_all_bytes) / sample_peak_bytes`.

---

## 3. Reusable TUI Workbench Framework (`compiler/cli/pkg/workbench/`)

`pkg/workbench` is intentionally domain-agnostic so future ANF SDK tools (such as **ANF Builder**) can embed their own pages and modals without duplicating shell infrastructure.

- **Core Contracts**:
  - `Workbench` / `WorkbenchHost`: owns the top menu bar (`F`/`E`/`V`/`T`/`S`/`H` + contextual accent menu), left Flow Navigator (`1..6`), collapsible Log drawer (`L`), theme manager (6 themes), locale switcher, and cancellable subprocess dispatch.
  - `PagePlugin`: supplies panes, keyboard/mouse handlers, dynamic contextual menu items, and status badge (`idle` / `running` / `pass` / `warn` / `fail`).
  - `ActionSpec`: single source of truth feeding the `Edit(E)` fallback menu, contextual menus, and the searchable executable Command Palette (`?` / `Ctrl+P`).
  - `SplitTree`: resizable adaptive tiling panes with mouse divider drag, double-click reset, keyboard resize (`[`/`]` / `Alt+Arrows`), and pane zoom (`z`).
  - `CustomModal` & `PathPicker`: floating overlays supporting keyboard and full mouse click/wheel/outside-dismiss.

### Geometry & Input UX Invariants

1. **Exact 1:1 Modal Mouse Hit-Testing**: Every modal computes its `(mw, mh)` in a shared helper used by **both** `Render` and `HandleMouse`, and obtains its top-left corner from `workbench.CenterBounds(w, h, mw, mh)` (matching `CenterOverlay`). Never write ad-hoc `(w-mw)/2` math that can drift by 1 row on odd terminal heights.
2. **Content-Aware Inline Edit Hints**: Active text/numeric inputs render through `workbench.InlineEditValue(buf, avail, hint)`. Short values always show `  (Enter 确认)` / `  (Enter to confirm)`; long paths in narrow columns prioritize preserving at least 21 columns of filename tail before gracefully degrading to `(Enter)` or cursor-only.
3. **Auto-Commit on Internal Form Click**: Clicking another row or a Confirm/Apply/Create/Export/Done button inside the same form/modal auto-commits the active edit buffer first. `Esc` and clicking outside a modal always cancel/discard without committing.
4. **Marquee Safety**: `MarqueeLine` pins single key-value label prefixes, scrolls only overflowing values, and freezes any line containing active edit cursors (`█` or `▏`) or horizontal dividers.

---

## 4. Layered Persistent Config & Project Lifecycle

### Persistent JSONC Configuration (`internal/config/`)

- File path: `~/.anf/compiler_cfg.json` (global) and `./.anf/compiler_cfg.json` (workspace).
- Supports `//` comments and trailing commas via `workbench.StripJSONC`.
- All struct fields are pointers so JSON `null` (or `""` for strings) means "unset / inherit default", while explicit `false` or `0` overrides defaults.
- `RenderTemplate(nil)` generates a self-documented template with every key set to `null` and bilingual comments matching UI wording.

### Project Lifecycle (`internal/project/`)

- **Manifest**: `anf_compiler.proj.json` with required `"tool": "anf-compiler"` guard (rejects foreign SDK project files cleanly; no legacy `anf_project.json` fallback). Preserves unknown JSON fields for forward compatibility and loads purely in memory without mutating disk until save.
- **Project-Scoped Directories**: Active projects isolate outputs under `<project_dir>/quant_out/`, `<project_dir>/bundle_out/`, and `<project_dir>/.anf_quant_cache/`.
- **Overwrite Safeguards**:
  - New Project on an existing project offers 3 choices: **Soft overwrite** (backup manifest + preserve assets), **Hard overwrite** (backup + whitelist `CleanManagedEntries` cleanup), or **Cancel**.
  - Export Package (`.anfc.zip`) on an existing archive offers 3 choices: **Save timestamped copy**, **Overwrite with `.bak`**, or **Cancel**.
- **Dirty Tracking, Undo & Prerequisite Gate**:
  - Unsaved project edits highlight the top-bar `[ProjName* Ctrl+S]` badge; `Ctrl+S` saves atomically and `settings.auto_save_project` (default `false`) saves after each change.
  - Rolling `.history/` snapshots (up to 10 lightweight runs stripping histogram arrays) power the Diff baseline picker; `u` performs 1-step A↔B Undo/Redo of the most recent quantization strategy change.
  - `model.inspected_sha256` gates downstream Quantize/Compile steps; jumping straight to them with an uninspected or modified ONNX prompts to run Inspect first and chains directly onward.

---

## 5. Anti-Drift Verification Guards & Extension Checklists

| Guard | What It Enforces Automatically |
| --- | --- |
| `TestConfigSchemaReflectNoDrift` | Bidirectional parity across `CompilerConfig`, `knownSchemaMap`, `RenderTemplate`, `mergeConfig`, and `CapturePersistentConfig`. |
| `TestProjectManifestReflectNoDrift` | Bidirectional parity between `project.Manifest` fields and `knownProjectKeys`. |
| `TestAntiDriftContractsAndNewFeatures` | Audits all 6 pages × 7 top-bar menus (no duplicate runes, no `j`/`k` conflicts, no empty labels, no legacy hints) plus dirty/auto-save/overwrite/undo/modal contracts. |
| `test_ooc_bit_exact_parity()` | Verifies branching `Conv+Split+Concat` topology with `OOC=OFF` vs `OOC=ON` vs `ooc_mem_mb=64` achieves exact `0.0` equality and byte-identical `quant_profile.json`. |
| `scripts/check_compat.py --strict-all` | Verifies `compat.json` synchronization across RTL, Tcl, C++, Go, and runtime. |
| i18n parity tests | Verifies `en-US.json` and `zh-CN.json` have identical keys and format placeholders. |

### Extension Checklists

- **Adding a persistent config key**: Add pointer field in `config.CompilerConfig` → add to `knownSchemaMap`, `validateConfig`, `mergeConfig`, and `RenderTemplate` → wire in `config_bridge.go` (`CapturePersistentConfig` / `ApplyPersistentConfig`) → run `go test ./internal/config ./internal/tui`.
- **Adding a TUI modal or page plugin**: Compute `(mw, mh)` in a shared helper + `CenterBounds` → use `InlineEditValue` for editable fields + auto-commit on internal form clicks → register actions via `ActionSpec` and localize all text in both `en-US.json` and `zh-CN.json` → run `go test ./pkg/workbench ./internal/tui`.
- **Adding a C++ quantization feature or backend**: Keep runtime execution knobs out of `quant_profile.json` and cache fingerprints → guard parallel inner loops with `g_in_ooc_worker` and reduce floating-point accumulators in deterministic index order → implement `TargetBackend` and register in `register_builtin_targets()` for new hardware targets → run `test_native_core` under empty `PATH`.
