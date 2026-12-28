#!/usr/bin/env python3
"""Assemble three-platform ANF-Compiler release archives and SHA256SUMS.txt."""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_tar_file(tf: tarfile.TarFile, src: Path, arcname: str, mode: int) -> None:
    info = tf.gettarinfo(str(src), arcname=arcname)
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    with src.open("rb") as fh:
        tf.addfile(info, fh)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required {label}: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Package three-platform ANF-Compiler archives and SHA256SUMS.txt."
    )
    parser.add_argument("--tag", required=True, help="Version or CI label (e.g. v1.1.0 or ci-1234abc)")
    parser.add_argument("--artifacts-dir", required=True, type=Path, help="Directory holding downloaded CI artifacts")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for archives and SHA256SUMS.txt")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root containing LICENSE, NOTICE, THIRD_PARTY_NOTICES, compat.json, and locales",
    )
    args = parser.parse_args()

    tag = args.tag.strip()
    if not tag:
        raise ValueError("--tag must be non-empty")

    art = args.artifacts_dir.resolve()
    out_dir = args.out_dir.resolve()
    repo_root = args.repo_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    common_files = [
        ("en-US.json", repo_root / "compiler" / "cli" / "locales" / "en-US.json"),
        ("zh-CN.json", repo_root / "compiler" / "cli" / "locales" / "zh-CN.json"),
        ("LICENSE", repo_root / "LICENSE"),
        ("NOTICE", repo_root / "NOTICE"),
        ("THIRD_PARTY_NOTICES", repo_root / "THIRD_PARTY_NOTICES"),
        ("compat.json", repo_root / "compat.json"),
    ]
    for name, src in common_files:
        require_file(src, f"common file '{name}'")

    linux_specs = [
        (
            "linux-amd64",
            art / "anf-cli-dist" / "linux-amd64" / "anf",
            art / "anf-cc-linux-amd64" / "anf-cc",
        ),
        (
            "linux-arm64",
            art / "anf-cli-dist" / "linux-arm64" / "anf",
            art / "anf-cc-linux-arm64" / "anf-cc",
        ),
    ]
    win_anf = art / "anf-cli-dist" / "windows-amd64" / "anf.exe"
    win_core = art / "anf-cc-windows-amd64" / "anf-cc.exe"

    for plat, anf_bin, core_bin in linux_specs:
        require_file(anf_bin, f"{plat} anf binary")
        require_file(core_bin, f"{plat} anf-cc binary")
    require_file(win_anf, "windows-amd64 anf.exe binary")
    require_file(win_core, "windows-amd64 anf-cc.exe binary")

    created: list[Path] = []

    for plat, anf_bin, core_bin in linux_specs:
        root_name = f"anf-compiler-{tag}-{plat}"
        archive_path = out_dir / f"{root_name}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tf:
            add_tar_file(tf, anf_bin, f"{root_name}/anf", 0o755)
            add_tar_file(tf, core_bin, f"{root_name}/anf-cc", 0o755)
            for name, src in common_files:
                add_tar_file(tf, src, f"{root_name}/{name}", 0o644)
        created.append(archive_path)
        print(f"Created {archive_path}")

    win_root = f"anf-compiler-{tag}-windows-amd64"
    win_zip = out_dir / f"{win_root}.zip"
    with zipfile.ZipFile(win_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(win_anf, f"{win_root}/anf.exe")
        zf.write(win_core, f"{win_root}/anf-cc.exe")
        for name, src in common_files:
            zf.write(src, f"{win_root}/{name}")
    created.append(win_zip)
    print(f"Created {win_zip}")

    created.sort(key=lambda p: p.name)
    checksum_lines = [f"{sha256_file(p)}  {p.name}" for p in created]
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8", newline="\n")

    # Re-read and self-verify every recorded SHA-256 digest.
    print("=== SHA256SUMS.txt ===")
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        expected_hash, filename = line.split("  ", 1)
        target = out_dir / filename
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual_hash}"
            )
        print(line)

    return 0


if __name__ == "__main__":
    sys.exit(main())
