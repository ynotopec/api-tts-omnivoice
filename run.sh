#!/usr/bin/env bash
set +x
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
inherited_key="${VLLM_API_KEY:-}"
if [[ -f "$APP_DIR/.env" ]]; then
  set -a
  source "$APP_DIR/.env"
  set +a
fi

HOST="${1:-${HOST:-127.0.0.1}}"
PORT="${2:-${PORT:-8091}}"
MODEL_ID="${MODEL_ID:-k2-fsa/OmniVoice}"
VENV_DIR="${VENV_DIR:-$HOME/venv/${APP_DIR##*/}}"
DTYPE="${DTYPE:-float32}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"

if [[ -n "${API_KEY_FILE:-}" ]]; then
  VLLM_API_KEY="$(<"$API_KEY_FILE")"
else
  VLLM_API_KEY="${VLLM_API_KEY:-${inherited_key:-${API_KEY:-}}}"
fi
unset API_KEY inherited_key
if [[ -z "$VLLM_API_KEY" || "$VLLM_API_KEY" == change-me ]]; then
  echo "ERROR: set VLLM_API_KEY in .env or configure API_KEY_FILE" >&2
  exit 1
fi
export VLLM_API_KEY
export HF_HOME="${HF_HOME:-$APP_DIR/.cache/huggingface}"
[[ "$HF_HOME" = /* ]] || HF_HOME="$APP_DIR/$HF_HOME"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export PYTHONUNBUFFERED=1

if [[ ! -x "$VENV_DIR/bin/vllm" ]]; then
  echo "ERROR: missing $VENV_DIR/bin/vllm. Run ./install.sh or set VENV_DIR." >&2
  exit 1
fi
export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"

ARGS=(serve "$MODEL_ID" --host "$HOST" --port "$PORT" --omni)
if [[ "$MODEL_ID" == k2-fsa/OmniVoice || -n "${STAGE_CONFIGS_PATH:-}" ]]; then
  STAGE_CONFIGS_PATH="${STAGE_CONFIGS_PATH:-$APP_DIR/omnivoice.yaml}"
  [[ -r "$STAGE_CONFIGS_PATH" ]] || { echo "Unreadable stage config" >&2; exit 1; }
  if [[ "$STAGE_CONFIGS_PATH" -ef "$APP_DIR/omnivoice.yaml" ]]; then
    case "$DTYPE" in
      float16|bfloat16)
        echo "WARNING: using float32 instead of $DTYPE for the OmniVoice decoder" >&2
        DTYPE=float32
        ;;
    esac
  fi
  ARGS+=(--stage-configs-path "$STAGE_CONFIGS_PATH")
fi
if [[ "$MODEL_ID" == k2-fsa/OmniVoice ]]; then
  case "$DTYPE" in
    float32|float16|bfloat16) ;;
    *) echo "Use float32, float16 or bfloat16 for OmniVoice" >&2; exit 1 ;;
  esac
  if [[ -n "${GPU_MEMORY_UTILIZATION:-}${MAX_MODEL_LEN:-}" ]]; then
    echo "WARNING: OmniVoice diffusion ignores GPU_MEMORY_UTILIZATION and MAX_MODEL_LEN" >&2
  fi
else
  ARGS+=(--gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.50}" --max-model-len "${MAX_MODEL_LEN:-4096}")
fi
ARGS+=(--dtype "$DTYPE")
case "$TRUST_REMOTE_CODE" in
  1|true) ARGS+=(--trust-remote-code) ;;
  0|false) ;;
  *) echo "Invalid TRUST_REMOTE_CODE" >&2; exit 1 ;;
esac

echo "Starting $MODEL_ID at http://$HOST:$PORT/v1/audio/speech"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} requested dtype=$DTYPE stage=${STAGE_CONFIGS_PATH:-auto}"
exec "$VENV_DIR/bin/vllm" "${ARGS[@]}"
