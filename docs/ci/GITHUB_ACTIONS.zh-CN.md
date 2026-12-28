[English](GITHUB_ACTIONS.md) · **简体中文**

# GitHub Actions CI 与自动发包流程

NPU4FPGA 在 [`.github/workflows/`](../../.github/workflows) 下维护两套 GitHub Actions 工作流，用于每次变更的跨平台自动化校验，以及在推送版本标签时自动构建并发布三平台 **ANF-Compiler** 压缩包。

## 1. 持续集成（[`ci.yml`](../../.github/workflows/ci.yml)）

在面向 `main` 或 `next` 的 `push` / `pull_request` 以及手动 `workflow_dispatch` 时触发。权限收窄为 `contents: read`，同一引用上被新提交替代的运行会自动取消。全部官方 Action 均已升级至 Node.js 24 原生大版本（`actions/checkout@v7`、`actions/setup-python@v7`、`actions/setup-go@v7`、`actions/upload-artifact@v7`、`actions/download-artifact@v8` 及 `msys2/setup-msys2@v2`）。

| Job | 运行器 / 环境 | 校验内容 |
| --- | --- | --- |
| `compat-and-hygiene` | `ubuntu-latest`（Python 3.11） | 运行 `scripts/check_compat.py` 与 `runtime/test_compat.py`；检查全部受跟踪 `*.sh` 为 LF 行尾；核对 `scripts/check_compat.py`、`scripts/package_compiler.py` 与 `verif/scripts/*.sh` 的 git 权限位为 `100755`；扫描全部受跟踪 Markdown 文件的相对路径链接 |
| `core-linux-x64` | `ubuntu-latest` + Docker `quay.io/pypa/manylinux2014_x86_64` | 构建 `anf-cc` 并运行 `test_native_core`；断言最高 `GLIBC_*` 符号版本 ≤ `GLIBC_2.17` 且无动态 `libstdc++.so` 依赖 |
| `core-linux-arm64` | `ubuntu-24.04-arm` + Docker `quay.io/pypa/manylinux2014_aarch64` | 构建 `anf-cc` 并运行 `test_native_core`；断言最高 `GLIBC_*` 符号版本 ≤ `GLIBC_2.17`（确保兼容 Ubuntu 22.04 KV260/KR260 板卡）且无动态 `libstdc++.so` 依赖 |
| `core-windows-x64` | `windows-latest` + MSYS2 UCRT64（`gcc`、`cmake`、`ninja`） | 调用 `compiler/core/scripts/build.ps1` 静态构建；用 `objdump -p` 校验仅依赖 Windows 系统 DLL；在精简 `PATH`（`C:\Windows\System32;C:\Windows`）下执行 `test_native_core.exe` |
| `cli-go` | `ubuntu-latest`（Go 1.22） | 执行 `go test -race -v ./...`、`CGO_ENABLED=0 go vet ./...` 与 `compiler/cli/scripts/build.sh` 三平台交叉编译（上传完整 `anf-cli-dist`） |
| `package-dry-run` | `ubuntu-latest`（Python 3.11） | 调用共用脚本 [`scripts/package_compiler.py`](../../scripts/package_compiler.py) 按 `ci-<short-sha>` 演练打包，用 `sha256sum -c` 自检 `SHA256SUMS.txt`，并上传三平台成品包 artifact `anf-compiler-ci-packages` |
| `e2e-smoke` | 矩阵：`ubuntu-latest`、`ubuntu-24.04-arm`、`windows-latest` | 下载 `anf-compiler-ci-packages`、核对 SHA-256、直接解包（Linux 不补 `chmod +x`，以验证 `0755` 权限位保留）、核对全部 8 个随包文件，并测试同目录自动发现 `anf-cc` 的 `anf targets`、`anf version`、`anf compat` 与 `anf web`（断言退出码 `2`）。Windows 仍在精简 `PATH`（`C:\Windows\System32;C:\Windows`）下运行 |

## 2. 三平台自动发包（[`release.yml`](../../.github/workflows/release.yml)）

在推送匹配 `v*` 的 Git 标签时触发，也支持通过 `workflow_dispatch` 手动演练打包（可选输入 `release_tag`，演练模式不会发布 GitHub Release）。需要 `permissions: contents: write`。

### 标签与契约门禁

`verify-release` 任务首先执行 `scripts/check_compat.py` 与 `runtime/test_compat.py`。在真实标签推送（`refs/tags/v*`）下，会强校验标签必须与 [`compat.json`](../../compat.json) 中的 `v<release_version>` 完全一致，不一致立即阻断发包。

### 发布产物

`package-and-release` 调用与 CI `package-dry-run` 共用的 [`scripts/package_compiler.py`](../../scripts/package_compiler.py) 组装三份独立压缩包与 `SHA256SUMS.txt`（并通过 `sha256sum -c` 自检）：

| 压缩包 | 包内根目录 |
| --- | --- |
| `anf-compiler-<tag>-linux-amd64.tar.gz` | `anf-compiler-<tag>-linux-amd64/` |
| `anf-compiler-<tag>-linux-arm64.tar.gz` | `anf-compiler-<tag>-linux-arm64/` |
| `anf-compiler-<tag>-windows-amd64.zip` | `anf-compiler-<tag>-windows-amd64/` |

每份压缩包包含：

- `anf` / `anf.exe`（Linux 权限 `0755`）
- `anf-cc` / `anf-cc.exe`（Linux 权限 `0755`）
- `en-US.json`、`zh-CN.json`（Linux 权限 `0644`）
- `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES`、`compat.json`（Linux 权限 `0644`）

真实标签推送时，通过 `gh release create`（重跑时用 `gh release upload --clobber`）自动上传全部压缩包与 `SHA256SUMS.txt` 并生成 Release Notes；手动 `workflow_dispatch` 仅上传为工作流 artifact。

## 3. 覆盖范围与限制

- FPGA 硬件流程（Vivado 2023.2 综合/位流、XSim UVM 1.2 回归）与 KV260 实板测试**不在** GitHub 托管运行器上执行，须在具备许可证的本地/实验环境及硬件上完成。
- 仓库不保存专有 `.onnx` 模型；重大或次版本打标前，建议在本地额外完成三平台真实模型端到端编译 SHA-256 一致性核对。

### 检测功能的本地检查

编译器归档不包含位流、模型和板端示例。托管 CI 的兼容性测试未覆盖原生 NMS 解码库。在已安装 NumPy 与 C++17 编译器的 Linux 环境中，从仓库根目录补充执行以下检查。XSim 与实板覆盖范围见[硬件验收记录](../verif/README.zh-CN.md#kv260)。

```bash
python3 scripts/check_compat.py --strict-all
bash runtime/build_postproc.sh
python3 runtime/test_postproc.py
```
