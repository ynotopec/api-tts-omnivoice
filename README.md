# OmniVoice speech API

Serve `k2-fsa/OmniVoice` at `POST /v1/audio/speech` with vLLM 0.19.0
and vLLM-Omni v0.19.0rc1. Native Linux and Docker use the same installer.

## Upgrade notes

* Rotate any key previously passed on the command line. A private key is
  required, including on loopback. Missing keys and `change-me` stop startup.
* Remove DTYPE from existing OmniVoice configurations. The bundled stage
  uses FP32. Old float16 and bfloat16 settings trigger a warning and revert
  to float32. Custom stage files retain their own precision policy.
* Remove `GPU_MEMORY_UTILIZATION` and `MAX_MODEL_LEN` for OmniVoice.
  They still pass through for other model IDs. The new defaults bind to
  loopback and disable remote model code. Check any existing HOST setting.
* No reinstall is required to try the new launcher on the pinned pair.
  Stop an existing named container explicitly before replacing it.

## Configuration

Use `VLLM_API_KEY` in a private `.env`. From the repository root, run
the following as the service user to generate a random key on first setup.
Existing files are preserved.

```bash
umask 077
python3 - <<'PYKEY'
from pathlib import Path
import secrets

template = Path(".env.example").read_text()
try:
    with open(".env", "x") as out:
        out.write(template.replace("VLLM_API_KEY=", "VLLM_API_KEY=" + secrets.token_hex(32)))
except FileExistsError:
    print("Existing .env preserved. Edit it to rotate credentials.")
PYKEY
chmod 600 .env
```

For an existing installation, edit the key in place. Legacy `API_KEY` is
still accepted when `VLLM_API_KEY` is absent or empty. Use simple unquoted
KEY=value lines and keep .env trusted. Native scripts source it as Bash.
Docker uses env-file syntax and exposes inline keys through `docker inspect`.
To avoid that, remove both inline keys and set only `API_KEY_FILE` to an
absolute path to a private key file. The file takes precedence when set.

The launcher exports VLLM_API_KEY to vLLM. Privileged users and processes
with permission to inspect its environment can still see the key, including
through `ps eww`. Use a dedicated account. Keep the listener on a trusted
network behind TLS and restrict routes, request sizes and concurrency at the
proxy. vLLM authentication does not cover every management endpoint.

## GPU selection

Leave `CUDA_VISIBLE_DEVICES` commented on a single GPU or when an orchestrator
manages visibility. Remove any old `CUDA_VISIBLE_DEVICES=0` line to inherit
the runtime setting. An explicit empty value hides all GPUs. OmniVoice uses
logical device 0 within the visible set. For the second physical GPU on a
native host, set `CUDA_VISIBLE_DEVICES=1` in .env. With Docker, instead run
`DOCKER_GPUS=device=1 ./docker-run.sh` to expose just that GPU (default
`--gpus all`). Leave CUDA_VISIBLE_DEVICES unset inside that container.

## Native Linux

Install Python tooling (uv or curl), git, FFmpeg and libsndfile first.
The default venv is ~/venv/<repository-directory>. The installer reuses it.
To change Python versions or isolate dependency changes, select a fresh
VENV_DIR in .env. Set VLLM_CUDA_TAG=cu130 for CUDA 13 if auto detection
fails, for example after a libcudart.so.12 import error. The CUDA 13 wheel
and PyTorch backend are selected together. Runtime dependencies are resolved
with vLLM. Omni is installed from its matching tag with --no-deps. Transitive
dependencies are not locked.

```bash
./install.sh
./run.sh
# Alternatively, bind to a specific interface in the foreground
source ./run.sh 10.0.1.1 8581
```

The launcher replaces the shell with vLLM. Positional host and port override
.env. For systemd, adapt the paths and user to the installation.

```ini
[Unit]
Description=OmniVoice TTS
After=network-online.target
Wants=network-online.target

[Service]
User=omnivoice
WorkingDirectory=/opt/api-tts-omnivoice
ExecStart=/opt/api-tts-omnivoice/run.sh
Restart=on-failure
RestartSec=5
UMask=0077

[Install]
WantedBy=multi-user.target
```

## Docker

Run `./docker-run.sh` with NVIDIA Container Toolkit. Docker builds for CUDA
13 by default. HOST and PORT control the published socket. The internal port
is 8091. The host cache is mounted at /app/.cache. Keep HF_HOME relative
to /app for persistence. The launcher mounts API_KEY_FILE read-only, uses
private shared memory (override with `SHM_SIZE=2g ./docker-run.sh`), and
runs in the foreground. Build arguments for version overrides must be set
at build time. Never put secrets in build arguments.

## OpenAI SDK

Export VLLM_API_KEY in the client environment and adjust the URL as needed.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8091/v1",
    api_key=os.environ["VLLM_API_KEY"],
)
with client.audio.speech.with_streaming_response.create(
    model="k2-fsa/OmniVoice", input="Bonjour.", voice="default", response_format="wav"
) as response:
    response.stream_to_file("output.wav")
```

## Resource and efficiency review

The [upstream stage](https://github.com/vllm-project/vllm-omni/blob/v0.19.0rc1/vllm_omni/model_executor/stage_configs/omnivoice.yaml)
uses one diffusion pipeline. Its explicit values win during the
[configuration merge](https://github.com/vllm-project/vllm-omni/blob/v0.19.0rc1/vllm_omni/entrypoints/utils.py).
The local omnivoice.yaml keeps upstream FP32 and inherits the remote-code
policy from the CLI. The [decoder](https://github.com/vllm-project/vllm-omni/blob/v0.19.0rc1/vllm_omni/model_executor/models/omnivoice/omnivoice_decoder.py)
accumulates RVQ outputs in float32 before a linear layer. Loading the entire
pipeline in FP16 or BF16 can leave incompatible input and weight types.
For a local model copy set STAGE_CONFIGS_PATH to the absolute path of this
YAML. Check any custom stage for overrides.

[OmniDiffusionConfig.from_kwargs](https://github.com/vllm-project/vllm-omni/blob/v0.19.0rc1/vllm_omni/diffusion/data.py)
filters unknown fields, including gpu_memory_utilization and max_model_len.
Neither provides a memory or input limit here. Weight storage, CUDA contexts,
temporary tensors and audio decoding all contribute. The
[pipeline](https://github.com/vllm-project/vllm-omni/blob/v0.19.0rc1/vllm_omni/diffusion/models/omnivoice/pipeline_omnivoice.py)
constructs a quadratic attention mask. Test long input separately. Limit
input length and concurrent work before exposing the service.

Use the host PID of the parent vLLM process. Run as the service user or root.

```bash
watch -n 2 python3 resources.py 138680
# In another terminal, with the key created above
set -a
source ./.env
set +a
python3 benchmark.py --host 10.0.1.1 --port 8581 --runs 10 --output output.wav
```

Replace the example PID after each restart. The snapshot reports proportional
resident memory (PSS), proportional swapped memory, host MemAvailable and
matching GPU processes. Sampling can miss peaks. On unified memory systems
avoid adding GPU usage to PSS. Check active paging with `vmstat 1` (si/so
after the first row). Host swap occupancy alone cannot identify the service.

Record idle, under-load and post-load samples with identical text,
background load and hardware. Compare short and long requests separately. The benchmark requires HTTP 401 without a key, validates authenticated
WAV framing, excludes one warm-up and prints median end-to-end latency and
real-time factor (elapsed seconds / audio seconds). RTF below 1 means faster
than playback. Listen to the samples for clipping, silence and pronunciation
changes. A valid WAV alone cannot establish quality. No hardware savings
are assumed.

## Startup diagnostics

If StageDiffusionProc exits during handshake, find the earliest child
exception. The engine runs a warm-up before announcing readiness. Check the
first error before changing dependencies. Keep logs private.

```bash
umask 077
log=$(mktemp)
bash ./run.sh 2>&1 | tee "$log"
grep -nE 'Dummy run failed|fatal error|Error:|Traceback' "$log" | head -25
```

On GB10, a PyTorch architecture warning alone does not establish a CUDA
failure. Test CUDA and PyTorch SDPA in the same venv with the same device
visibility. This checks basic kernels only.

```bash
~/venv/api-tts-omnivoice/bin/python - <<'PYCUDA'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())
print(torch.cuda.get_arch_list())
q = torch.ones((1, 2, 64, 64), device="cuda", dtype=torch.float32)
y = torch.nn.functional.scaled_dot_product_attention(q, q, q)
torch.testing.assert_close(y, q)
print("CUDA FP32 SDPA OK")
PYCUDA
```

## Offline tests

Run `python3 -m unittest -v` on Linux with PyYAML. Tests use stub executables
and a loopback HTTP server. They do not download weights or exercise CUDA.
