#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"${CXX:-g++}" -std=c++17 -O3 -fPIC -shared postproc_neon.cpp -o postproc_neon.so
