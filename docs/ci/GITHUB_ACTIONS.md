**English** · [简体中文](GITHUB_ACTIONS.zh-CN.md)

# GitHub Actions CI & Automated Release

NPU4FPGA uses two GitHub Actions workflows under [`.github/workflows/`](../../.github/workflows) to validate repository contracts on every change and publish three-platform **ANF-Compiler** archives on every version tag.

## 1. Continuous Integration ([`ci.yml`](../../.github/workflows/ci.yml))

Triggered on `push` and `pull_request` targeting `main` or `next`, as well as manual `workflow_dispatch`. Permissions are restricted to `contents: read`, and superseded runs on the same ref are canceled automatically. All official actions use Node.js 24-native major versions (`actions/checkout@v7`, `actions/setup-python@v7`, `actions/setup-go@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, and `msys2/setup-msys2@v2`).

| Job | Runner / Environment | What it verifies |
| --- | --- | --- |
| `compat-and-hygiene` | `ubuntu-latest` (Python 3.11) | `scripts/check_compat.py`, `runtime/test_compat.py`, LF endings on all tracked `*.sh`, git mode `100755` on `scripts/check_compat.py`, `scripts/package_compiler.py`, and `verif/scripts/*.sh`, and zero broken relative Markdown links |
| `core-linux-x64` | `ubuntu-latest` + Docker `quay.io/pypa/manylinux2014_x86_64` | Builds `anf-cc` and runs `test_native_core`; asserts max required `GLIBC_*` symbol ≤ `GLIBC_2.17` and no dynamic `libstdc++.so` |
| `core-linux-arm64` | `ubuntu-24.04-arm` + Docker `quay.io/pypa/manylinux2014_aarch64` | Builds `anf-cc` and runs `test_native_core`; asserts max required `GLIBC_*` symbol ≤ `GLIBC_2.17` (ensuring compatibility with Ubuntu 22.04 KV260/KR260 boards) and no dynamic `libstdc++.so` |
| `core-windows-x64` | `windows-latest` + MSYS2 UCRT64 (`gcc`, `cmake`, `ninja`) | Static build via `compiler/core/scripts/build.ps1`; inspects PE imports via `objdump -p` (system DLLs only); runs `test_native_core.exe` under minimal `PATH` (`C:\Windows\System32;C:\Windows`) |
| `cli-go` | `ubuntu-latest` (Go 1.22) | `go test -race -v ./...`, `CGO_ENABLED=0 go vet ./...`, and three-platform cross-build via `compiler/cli/scripts/build.sh` (uploads full `anf-cli-dist`) |
| `package-dry-run` | `ubuntu-latest` (Python 3.11) | Runs the shared [`scripts/package_compiler.py`](../../scripts/package_compiler.py) script with tag `ci-<short-sha>`, verifies `SHA256SUMS.txt` via `sha256sum -c`, and uploads the three ready-to-use archives as artifact `anf-compiler-ci-packages` |
| `e2e-smoke` | Matrix: `ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest` | Downloads `anf-compiler-ci-packages`, verifies SHA-256, extracts without `chmod +x` (verifying `0755` preservation on Linux), checks all 8 bundled files, and runs sibling auto-discovery smoke (`anf targets`, `anf version`, `anf compat`, and `anf web` asserting exit code `2`). Windows runs under minimal `PATH` (`C:\Windows\System32;C:\Windows`) |

## 2. Three-Platform Release ([`release.yml`](../../.github/workflows/release.yml))

Triggered by pushing a version tag matching `v*`, or manually via `workflow_dispatch` (with optional `release_tag` for dry-run packaging without creating a GitHub Release). Requires `permissions: contents: write`.

### Tag and contract guard

The `verify-release` job runs `scripts/check_compat.py` and `runtime/test_compat.py` first. On tag pushes (`refs/tags/v*`), it requires the Git tag to match `v<release_version>` in [`compat.json`](../../compat.json) exactly; mismatches abort the release before any artifacts are published.

### Release archives

`package-and-release` calls the shared [`scripts/package_compiler.py`](../../scripts/package_compiler.py) script (also exercised in CI by `package-dry-run`) to assemble three self-contained archives alongside `SHA256SUMS.txt` (verified with `sha256sum -c`):

| Archive | Root folder |
| --- | --- |
| `anf-compiler-<tag>-linux-amd64.tar.gz` | `anf-compiler-<tag>-linux-amd64/` |
| `anf-compiler-<tag>-linux-arm64.tar.gz` | `anf-compiler-<tag>-linux-arm64/` |
| `anf-compiler-<tag>-windows-amd64.zip` | `anf-compiler-<tag>-windows-amd64/` |

Each archive contains:

- `anf` / `anf.exe` (`0755` on Linux)
- `anf-cc` / `anf-cc.exe` (`0755` on Linux)
- `en-US.json`, `zh-CN.json` (`0644` on Linux)
- `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES`, `compat.json` (`0644` on Linux)

On real tag pushes, `gh release create` (or `gh release upload --clobber` on re-runs) publishes all three archives and `SHA256SUMS.txt` with auto-generated release notes. On `workflow_dispatch`, the files are uploaded only as workflow artifacts.

## 3. Scope & Limitations

- Hardware FPGA flows (Vivado 2023.2 synthesis/bitstream, XSim UVM 1.2 regression) and KV260 on-board runs are **not** executed on GitHub-hosted runners and must be run on licensed local/lab workstations and hardware.
- No proprietary `.onnx` models are stored in the repository; end-to-end model compilation parity across platforms should be validated locally before tagging major/minor releases.

### Local checks for detection changes

The compiler archives exclude board overlays, models and runtime demos. The hosted compatibility tests do not exercise the native NMS decoder. On Linux with NumPy and a C++17 compiler, run these additional checks from the repository root. See [hardware validation](../../verif/README.md#kv260) for separate XSim and board coverage.

```bash
python3 scripts/check_compat.py --strict-all
bash runtime/build_postproc.sh
python3 runtime/test_postproc.py
```
