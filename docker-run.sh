#!/usr/bin/env bash
set +x
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
[[ -f .env ]] || { echo "Create .env first" >&2; exit 1; }
bind_host="${HOST:-}"
bind_port="${PORT:-}"
# Read simple Docker env-file values without executing shell code.
read_setting() {
  awk -v key="$1" 'index($0, key "=") == 1 {v=substr($0,length(key)+2)} END {print v}' .env
}
HOST="$(read_setting HOST)"
PORT="$(read_setting PORT)"
API_KEY_FILE="$(read_setting API_KEY_FILE)"
IMAGE="${IMAGE:-api-omnivoice:latest}"
NAME="${NAME:-api-omnivoice}"
args=()
if [[ -n "${API_KEY_FILE:-}" ]]; then
  [[ -f "$API_KEY_FILE" ]] || { echo "Missing API_KEY_FILE" >&2; exit 1; }
  args+=(--mount "type=bind,src=$(realpath "$API_KEY_FILE"),dst=/run/secrets/omnivoice,readonly"
         -e API_KEY_FILE=/run/secrets/omnivoice)
fi

docker build -t "$IMAGE" .
exec docker run --rm --name "$NAME" --gpus "${DOCKER_GPUS:-all}" \
  --shm-size "${SHM_SIZE:-1g}" \
  -p "${bind_host:-${HOST:-127.0.0.1}}:${bind_port:-${PORT:-8091}}:8091" \
  --env-file .env "${args[@]}" \
  -v "$PWD/.cache:/app/.cache" "$IMAGE"
