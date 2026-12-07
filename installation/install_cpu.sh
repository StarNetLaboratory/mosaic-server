#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo 'Usage: bash installation/install_cpu.sh [--source | --wheels APPROVED_WHEEL_DIR] NEW_VENV'
  echo 'Source mode installs the exported repository and packages/mosaic-inference.'
  echo 'Wheel mode requires one approved inference wheel and one approved server wheel.'
}
root=$(cd "$(dirname "$0")/.." && pwd)
mode=auto
wheel_dir=
case ${1:-} in
  -h|--help) usage; exit 0 ;;
  --source) mode=source; shift ;;
  --wheels) mode=wheels; wheel_dir=${2:?Pass an approved wheel directory}; shift 2 ;;
esac
if test "$#" -ne 1; then usage >&2; exit 2; fi
venv_path=$1
if test -e "$venv_path"; then echo 'Refusing to overwrite an existing environment' >&2; exit 1; fi
if test "$mode" = auto; then
  if test -f "$root/packages/mosaic-inference/pyproject.toml"; then mode=source
  else mode=wheels; wheel_dir="$root/distributions"; fi
fi
if test "$mode" = source; then
  test -f "$root/pyproject.toml" && test -f "$root/packages/mosaic-inference/pyproject.toml" || {
    echo 'Source mode requires the exported public source repository root' >&2; exit 2;
  }
  projects=("$root/packages/mosaic-inference" "$root")
else
  shopt -s nullglob
  inference_wheels=("$wheel_dir"/mosaic_inference-*.whl)
  server_wheels=("$wheel_dir"/mosaic_mcp_server-*.whl)
  if test "${#inference_wheels[@]}" -ne 1 || test "${#server_wheels[@]}" -ne 1; then
    echo 'Supply exactly one approved inference wheel and one approved server wheel with --wheels DIR' >&2; exit 2
  fi
  projects=("${inference_wheels[0]}" "${server_wheels[0]}")
fi
python3.11 -m venv "$venv_path"
"$venv_path/bin/python" -m pip install --upgrade pip
"$venv_path/bin/python" -m pip install torch==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
"$venv_path/bin/python" -m pip install -r "$root/installation/requirements-runtime.lock"
"$venv_path/bin/python" -m pip install --no-deps "${projects[@]}"
"$venv_path/bin/python" -m pip check
"$venv_path/bin/python" -c 'import torch; assert torch.version.cuda is None; print(torch.__version__)'
