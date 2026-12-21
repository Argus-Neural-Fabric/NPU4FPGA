#!/bin/bash
set -e
script_dir="$(dirname -- "$(readlink -f -- "$0")")"
if [ -f /etc/profile.d/xrt_setup.sh ]; then source /etc/profile.d/xrt_setup.sh; fi
if [ -f /etc/profile.d/pynq_venv.sh ]; then source /etc/profile.d/pynq_venv.sh; fi
export XILINX_XRT=${XILINX_XRT:-/usr}
exec /usr/local/share/pynq-venv/bin/python3 -B "$script_dir/bench.py" "$@"
