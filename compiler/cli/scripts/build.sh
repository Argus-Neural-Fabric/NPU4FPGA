#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
OUT_DIR="${1:-$FRONTEND_DIR/dist}"

VERSION="1.1.0"
if [[ -f "$REPO_ROOT/compat.json" ]] && command -v python3 >/dev/null 2>&1; then
  VERSION="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["release_version"])' "$REPO_ROOT/compat.json" 2>/dev/null || echo 1.1.0)"
fi
GIT_COMMIT="$(git -C "$REPO_ROOT" rev-parse --short=8 HEAD 2>/dev/null || echo dev)"
BUILD_DATE="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
COMPAT_PKG="github.com/Argus-Neural-Fabric/NPU4FPGA/compiler/cli/internal/compat"
LDFLAGS="-s -w -X ${COMPAT_PKG}.FrontendVersion=${VERSION} -X ${COMPAT_PKG}.GitCommit=${GIT_COMMIT} -X ${COMPAT_PKG}.BuildDate=${BUILD_DATE}"

mkdir -p "$OUT_DIR/linux-amd64" "$OUT_DIR/linux-arm64" "$OUT_DIR/windows-amd64"
(
  cd "$FRONTEND_DIR"
  CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="$LDFLAGS" -o "$OUT_DIR/linux-amd64/anf" ./cmd/anf
  CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="$LDFLAGS" -o "$OUT_DIR/linux-arm64/anf" ./cmd/anf
  CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -trimpath -ldflags="$LDFLAGS" -o "$OUT_DIR/windows-amd64/anf.exe" ./cmd/anf
)
for target in linux-amd64 linux-arm64 windows-amd64; do
  cp "$FRONTEND_DIR"/locales/*.json "$OUT_DIR/$target/"
  for doc in LICENSE NOTICE THIRD_PARTY_NOTICES; do
    if [[ -f "$REPO_ROOT/$doc" ]]; then
      cp "$REPO_ROOT/$doc" "$OUT_DIR/$target/"
    fi
  done
done
echo "Built anf v${VERSION} (git=${GIT_COMMIT}, built=${BUILD_DATE}) for 3 platforms into ${OUT_DIR}"
