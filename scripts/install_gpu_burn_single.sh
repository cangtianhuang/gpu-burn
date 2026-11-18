#!/usr/bin/env bash
set -euo pipefail

script_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "$script_dir/../../.dotfiles/lib/script_ui.sh"

source_file="${GPU_BURN_SOURCE:-$script_dir/gpu_burn.py}"
prefix="${PREFIX:-/usr/local}"
destination="$prefix/bin/gpu-burn"
python="${GPU_BURN_PYTHON:-/usr/local/bin/python3}"
utilization="${GPU_BURN_UTILIZATION:-100}"
temporary=""

usage() {
  printf '用法: %s [--utilization PERCENT]\n' "${0##*/}" >&2
  printf '  安装后 gpu-burn run 的默认 GPU 利用率，范围为 (0, 100]，默认 100。\n' >&2
}

fail() {
  _script_ui_error "$*"
  exit 1
}

while (($#)); do
  case "$1" in
    --utilization|-u)
      (($# >= 2)) || { usage; fail '--utilization 缺少数值'; }
      utilization="$2"
      shift 2
      ;;
    --utilization=*)
      utilization="${1#*=}"
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      usage
      fail "未知参数: $1"
      ;;
  esac
done

[[ "$utilization" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || \
  fail "GPU 利用率必须是数字: $utilization"
awk -v value="$utilization" 'BEGIN { exit !(value > 0 && value <= 100) }' || \
  fail "GPU 利用率必须在 (0, 100] 范围内: $utilization"

preflight() {
  [[ -f "$source_file" ]] || { printf '源文件不存在: %s\n' "$source_file" >&2; return 1; }
  [[ -x "$python" ]] || { printf 'Python 解释器不可执行: %s\n' "$python" >&2; return 1; }
  "$python" -c 'import paddle; assert paddle.is_compiled_with_cuda(), "Paddle has no CUDA support"'
}

prepare_destination() {
  [[ -d "$prefix/bin" ]] || install -d -m 0755 "$prefix/bin"
  [[ -w "$prefix/bin" ]] || {
    printf '%s 不可写，请使用 root 安装\n' "$prefix/bin" >&2
    return 1
  }
}

install_candidate() {
  temporary="$prefix/bin/.gpu-burn.$$"
  trap 'rm -f "$temporary"' EXIT HUP INT TERM
  install -m 0755 "$source_file" "$temporary"
  "$python" - "$temporary" "$utilization" <<'PY'
from pathlib import Path
import re
import sys

path, value = sys.argv[1:]
text = Path(path).read_text(encoding="utf-8")
updated, count = re.subn(
    r"^DEFAULT_UTILIZATION = [0-9.]+$",
    f"DEFAULT_UTILIZATION = {value}",
    text,
    count=1,
    flags=re.MULTILINE,
)
if count != 1:
    raise SystemExit("gpu_burn.py 缺少 DEFAULT_UTILIZATION 配置")
Path(path).write_text(updated, encoding="utf-8")
PY
  "$python" -c 'import pathlib, sys; compile(pathlib.Path(sys.argv[1]).read_text(), sys.argv[1], "exec")' "$temporary"
  "$temporary" --version >/dev/null
  "$temporary" run --help | grep -q -- '--devices' || return 1
  "$temporary" run --help | grep -q -- '--utilization' || return 1
}

commit_candidate() {
  if [[ -f "$destination" ]] && cmp -s "$temporary" "$destination"; then
    rm -f "$temporary"
    temporary=""
    _script_ui_info "已是最新版本: $destination"
  else
    mv -f "$temporary" "$destination"
    temporary=""
    chmod 0755 "$destination"
    _script_ui_success "已安装: $destination"
  fi
  "$destination" --version
}

SCRIPT_UI_NO_SPINNER="${INSTALL_GPU_BURN_NO_SPINNER:-${SCRIPT_UI_NO_SPINNER:-0}}"
SCRIPT_UI_VERBOSE="${INSTALL_GPU_BURN_VERBOSE:-${SCRIPT_UI_VERBOSE:-0}}"
_script_ui_init
printf '\n  GPU burn 安装器\n\n' >&2

if ! _script_ui_run '检查 Paddle CUDA 环境' preflight; then
  fail "Paddle CUDA 环境不可用（Python: $python）"
fi
if ! _script_ui_run '准备安装目录' prepare_destination; then
  fail "安装目录不可用: $prefix/bin"
fi
if ! _script_ui_run "安装 gpu-burn（默认利用率 ${utilization}%）" install_candidate; then
  fail 'gpu-burn 安装包校验失败'
fi
if ! _script_ui_run '提交 gpu-burn 安装' commit_candidate; then
  fail "无法写入: $destination"
fi

printf '\n%s完成%s  默认 GPU 利用率: %s%%\n' \
  "$_SCRIPT_UI_COLOR_GREEN" "$_SCRIPT_UI_COLOR_RESET" "$utilization" >&2
printf '  运行示例: gpu-burn run --utilization 50\n\n' >&2
_script_ui_cleanup
