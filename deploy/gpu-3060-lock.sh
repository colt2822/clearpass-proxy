#!/usr/bin/env bash
# gpu-lock.sh wrapper for clearpass-proxy deployments.
#
# One exclusive flock serializes VRAM access on a single-GPU host so that a
# local inference server and short-lived batch jobs never collide (OOM).
#
#   * the inference unit holds the lock for its lifetime (`--hold`)
#   * a batch job takes the lock and preempts that unit (`--preempt`)
#
# Usage:
#   gpu-3060-lock.sh [options] [-- command...]
#     --preempt              stop WORKER_SERVICE while holding the lock, restart on exit
#     --hold                 hold the lock without running a command (blocks until signalled)
#     --status               report free/held and exit (0 free, 1 held)
#     --wait SECONDS         lock acquisition timeout (default 180; exit 75 on timeout)
#     --lock-file PATH       override the lock file
#     --service NAME         worker unit to preempt (default $WORKER_SERVICE)
#
# Environment: WORKER_SERVICE (default llama-server.service), GPU_LOCK_FILE,
#              GPU_LOCK_WAIT, GPU_VRAM_WAIT, SYSTEMCTL_CMD (default "systemctl --user").
set -euo pipefail

LOCK_FILE="${GPU_LOCK_FILE:-/run/lock/clearpass-gpu.lock}"
WORKER_SERVICE="${WORKER_SERVICE:-llama-server.service}"
WAIT_S="${GPU_LOCK_WAIT:-180}"
VRAM_WAIT_S="${GPU_VRAM_WAIT:-30}"
SYSTEMCTL_CMD="${SYSTEMCTL_CMD:-systemctl --user}"
PREEMPT=0
HOLD=0
STATUS=0

usage() {
  sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
}

while (($#)); do
  case "$1" in
    --preempt) PREEMPT=1; shift ;;
    --hold) HOLD=1; shift ;;
    --status) STATUS=1; shift ;;
    --wait) WAIT_S="${2:?--wait needs seconds}"; shift 2 ;;
    --lock-file) LOCK_FILE="${2:?--lock-file needs a path}"; shift 2 ;;
    --service) WORKER_SERVICE="${2:?--service needs a unit name}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    *) break ;;
  esac
done

lock_dir="$(dirname "$LOCK_FILE")"
if [[ ! -d "$lock_dir" || ! -w "$lock_dir" ]]; then
  LOCK_FILE="/tmp/clearpass-gpu.lock"
fi

exec 9>"$LOCK_FILE"

if [[ "$STATUS" == 1 ]]; then
  if flock -x -n 9; then
    printf 'gpu-lock: free   lock=%s\n' "$LOCK_FILE"
    exit 0
  fi
  printf 'gpu-lock: held   lock=%s\n' "$LOCK_FILE"
  exit 1
fi

if ! flock -x -w "$WAIT_S" 9; then
  printf 'gpu-lock: timed out after %ss waiting for %s\n' "$WAIT_S" "$LOCK_FILE" >&2
  exit 75
fi

STOPPED=0

cleanup() {
  local rc=$?
  if [[ "$STOPPED" == 1 ]]; then
    printf 'gpu-lock: restarting %s\n' "$WORKER_SERVICE" >&2
    $SYSTEMCTL_CMD start "$WORKER_SERVICE" || printf 'gpu-lock: %s did not restart\n' "$WORKER_SERVICE" >&2
    STOPPED=0
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

vram_in_use() {
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  local rows
  rows=$(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader 2>/dev/null || true)
  [[ -n "${rows:-}" ]]
}

wait_for_vram_release() {
  local deadline=$((SECONDS + VRAM_WAIT_S))
  while vram_in_use; do
    if (( SECONDS >= deadline )); then
      printf 'gpu-lock: VRAM still held after %ss; continuing\n' "$VRAM_WAIT_S" >&2
      return 1
    fi
    sleep 0.5
  done
  return 0
}

if [[ "$PREEMPT" == 1 ]]; then
  if $SYSTEMCTL_CMD is-active --quiet "$WORKER_SERVICE" 2>/dev/null; then
    printf 'gpu-lock: preempting %s\n' "$WORKER_SERVICE" >&2
    STOPPED=1
    $SYSTEMCTL_CMD stop "$WORKER_SERVICE" || true
    wait_for_vram_release || true
  fi
fi

if (($#)); then
  "$@"
  exit $?
fi

if [[ "$HOLD" == 1 ]]; then
  printf 'gpu-lock: holding %s (pid %s)\n' "$LOCK_FILE" "$$" >&2
  while :; do
    sleep 3600 &
    wait $!
  done
fi

printf 'gpu-lock: nothing to do (pass --hold or a command)\n' >&2
usage >&2
exit 2
