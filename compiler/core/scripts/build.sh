#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${1:-$NATIVE_DIR/build}"

check_cxx() {
  local c="$1"
  [ -x "$c" ] || command -v "$c" >/dev/null 2>&1 || return 1
  local ver
  ver="$("$c" -dumpfullversion -dumpversion 2>/dev/null || "$c" -dumpversion 2>/dev/null || echo 0)"
  local major="${ver%%.*}"
  if "$c" --version 2>/dev/null | grep -qi clang; then
    [ "$major" -ge 7 ] 2>/dev/null && return 0 || return 1
  else
    [ "$major" -ge 8 ] 2>/dev/null && return 0 || return 1
  fi
}

CXX_BIN="${CXX:-}"
if [ -z "$CXX_BIN" ] || ! check_cxx "$CXX_BIN"; then
  CXX_BIN=""
  for cand in g++ \
    /opt/rh/devtoolset-11/root/usr/bin/g++ \
    /opt/rh/devtoolset-10/root/usr/bin/g++ \
    /opt/rh/devtoolset-9/root/usr/bin/g++ \
    /opt/rh/devtoolset-8/root/usr/bin/g++ \
    clang++; do
    if check_cxx "$cand"; then
      CXX_BIN="$cand"
      break
    fi
  done
fi

if [ -z "$CXX_BIN" ]; then
  echo "ERROR: No C++17-capable compiler found (need GCC >= 8 or Clang >= 7)." >&2
  echo "On CentOS 7, install devtoolset-8/9/10/11 (e.g. yum install devtoolset-9-gcc-c++)." >&2
  exit 1
fi

case "$CXX_BIN" in
  /opt/rh/devtoolset-*)
    export PATH="$(dirname "$CXX_BIN"):$PATH"
    ;;
esac

CMAKE_BIN=""
for cand in cmake3 cmake; do
  if command -v "$cand" >/dev/null 2>&1; then
    cv="$("$cand" --version | head -n 1 | grep -oE '[0-9]+\.[0-9]+' | head -n 1 || echo 0.0)"
    cmaj="${cv%%.*}"
    cmin="${cv#*.}"
    if [ "${cmaj:-0}" -gt 3 ] || { [ "${cmaj:-0}" -eq 3 ] && [ "${cmin:-0}" -ge 16 ]; }; then
      CMAKE_BIN="$cand"
      break
    fi
  fi
done

if [ -n "$CMAKE_BIN" ]; then
  echo "Using CXX=$CXX_BIN and CMAKE=$CMAKE_BIN"
  CXX="$CXX_BIN" "$CMAKE_BIN" -S "$NATIVE_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DANF_STATIC=ON -DANF_BUILD_TESTS=ON
  "$CMAKE_BIN" --build "$BUILD_DIR" -j"$(nproc 2>/dev/null || echo 2)"
  ctest_bin="$(dirname "$CMAKE_BIN")/ctest"
  if [ ! -x "$ctest_bin" ]; then ctest_bin="ctest"; fi
  "$ctest_bin" --test-dir "$BUILD_DIR" --output-on-failure
else
  echo "Using direct C++17 build (no CMake >= 3.16 found): CXX=$CXX_BIN"
  mkdir -p "$BUILD_DIR"
  cver="$("$CXX_BIN" -dumpfullversion -dumpversion 2>/dev/null || "$CXX_BIN" -dumpversion 2>/dev/null || echo 0)"
  cmaj="${cver%%.*}"
  EXTRA_FS_LIB=""
  if ! "$CXX_BIN" --version 2>/dev/null | grep -qi clang && [ "${cmaj:-0}" -lt 9 ]; then
    EXTRA_FS_LIB="-lstdc++fs"
  fi
  CORE_SRCS=()
  for f in "$NATIVE_DIR"/src/*.cpp; do
    [ "$(basename "$f")" = "main.cpp" ] && continue
    CORE_SRCS+=("$f")
  done
  STATIC_FLAGS="-static-libgcc"
  if printf 'int main(){return 0;}\n' | "$CXX_BIN" -x c++ - -static-libgcc -static-libstdc++ -o "$BUILD_DIR/.anf_link_probe" >/dev/null 2>&1; then
    STATIC_FLAGS="-static-libgcc -static-libstdc++"
  fi
  rm -f "$BUILD_DIR/.anf_link_probe"
  "$CXX_BIN" -std=c++17 -O3 -Wall -Wextra -I"$NATIVE_DIR/include" \
    "$NATIVE_DIR/src/main.cpp" "${CORE_SRCS[@]}" \
    $STATIC_FLAGS -pthread $EXTRA_FS_LIB -o "$BUILD_DIR/anf-cc"
  "$CXX_BIN" -std=c++17 -O3 -Wall -Wextra -I"$NATIVE_DIR/include" \
    "$NATIVE_DIR/tests/test_native_core.cpp" "${CORE_SRCS[@]}" \
    $STATIC_FLAGS -pthread $EXTRA_FS_LIB -o "$BUILD_DIR/test_native_core"
  "$BUILD_DIR/test_native_core"
fi
