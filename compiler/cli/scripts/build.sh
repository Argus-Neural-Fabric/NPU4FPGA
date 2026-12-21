#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="${1:-$FRONTEND_DIR/dist}"
mkdir -p "$OUT_DIR/linux-amd64" "$OUT_DIR/linux-arm64" "$OUT_DIR/windows-amd64"
(
  cd "$FRONTEND_DIR"
  CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o "$OUT_DIR/linux-amd64/anf" ./cmd/anf
  CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o "$OUT_DIR/linux-arm64/anf" ./cmd/anf
  CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o "$OUT_DIR/windows-amd64/anf.exe" ./cmd/anf
)
cp "$FRONTEND_DIR"/locales/*.json "$OUT_DIR/linux-amd64/"
cp "$FRONTEND_DIR"/locales/*.json "$OUT_DIR/linux-arm64/"
cp "$FRONTEND_DIR"/locales/*.json "$OUT_DIR/windows-amd64/"
