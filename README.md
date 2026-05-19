# api-omnivoice

OpenAI-compatible TTS API for `k2-fsa/OmniVoice` using `vLLM-Omni`.

Endpoint:

```text
POST /v1/audio/speech
```

## Important

`vllm-omni` is very sensitive to the installed `vllm` version.

This project pins:

```text
vllm==0.19.0
```

and installs `vllm-omni` with:

```bash
--no-deps
```

This avoids:

```text
ModuleNotFoundError: No module named 'vllm.inputs.data'
```

## Native install

```bash
cp .env.example .env
nano .env

chmod +x install.sh run.sh
./install.sh
source ./run.sh 0.0.0.0 8091
```


### CUDA 13 / `libcudart.so.12` install failures

On CUDA 13 systems, `install.sh` auto-selects the vLLM `+cu130` wheel when it can detect CUDA 13 from `libcudart`, `/usr/local/cuda*`, `nvidia-smi`, or `nvcc`. If your machine still installs a default CUDA 12 vLLM wheel and verification fails with `libcudart.so.12: cannot open shared object file`, force the CUDA 13 wheel before reinstalling:

```bash
VLLM_CUDA_TAG=cu130 ./install.sh
```

You can also put this in `.env`:

```bash
VLLM_CUDA_TAG=cu130
```

## Test health / models

```bash
curl http://127.0.0.1:8091/v1/models \
  -H "Authorization: Bearer change-me"
```

## Test TTS with curl

```bash
curl -X POST http://127.0.0.1:8091/v1/audio/speech \
  -H "Authorization: Bearer ***" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "k2-fsa/OmniVoice",
    "input": "Bonjour, ceci est un test de synthèse vocale avec OmniVoice.",
    "voice": "default",
    "response_format": "wav"
  }' \
  --output output.wav
```

## Test TTS with OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8091/v1",
    api_key="change-me",
)

response = client.audio.speech.create(
    model="k2-fsa/OmniVoice",
    voice="default",
    input="Bonjour, ceci est un test.",
    response_format="wav",
)

response.stream_to_file("output.wav")
```

## Voice Cloning (Clone de voix)

OmniVoice supporte le voice cloning de deux manières :

### Méthode 1 : Upload persistant d'une voix

Upload une voix une fois, puis réutilise-la par nom :

```bash
# 1. Upload la voix (nécessite ref_text pour un meilleur résultat)
curl -X POST http://127.0.0.1:8091/v1/audio/voices \
  -H "Authorization: Bearer ***" \
  -F "audio_sample=@reference.wav" \
  -F "name=ma_voix" \
  -F "ref_text=Transcription exacte de la référence audio" \
  -F "consent=I have permission to use this voice"

# 2. Utiliser la voix uploadée
curl -X POST http://127.0.0.1:8091/v1/audio/speech \
  -H "Authorization: Bearer ***" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "k2-fsa/OmniVoice",
    "input": "Bonjour, parlez avec ma voix personnalisée.",
    "voice": "ma_voix",
    "response_format": "wav"
  }' --output cloned.wav

# 3. Lister les voix uploadées
curl http://127.0.0.1:8091/v1/audio/voices \
  -H "Authorization: Bearer ***"

# 4. Supprimer une voix uploadée
curl -X DELETE "http://127.0.0.1:8091/v1/audio/voices/ma_voix" \
  -H "Authorization: Bearer ***"
```

### Méthode 2 : Cloning inline (sans upload)

Envoyer l'audio de référence directement dans la requête de speech :

```bash
# Générer le base64 de la référence audio
REF_B64=$(base64 -w0 reference.wav)

curl -X POST http://127.0.0.1:8091/v1/audio/speech \
  -H "Authorization: Bearer ***" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "k2-fsa/OmniVoice",
    "input": "Bonjour, clonez ma voix à la volée.",
    "voice": "default",
    "ref_audio": "data:audio/wav;base64,'${REF_B64}'",
    "ref_text": "Transcription de la référence audio",
    "response_format": "wav"
  }' --output cloned_inline.wav
```

### Script client Python

Un client complet est fourni :

```bash
# Clone inline
python voice_cloning_client.py \
  --api-url http://localhost:8091 \
  --text "Bonjour, parlez comme dans l'exemple." \
  --ref-audio ./reference.wav \
  --ref-text "Transcription de la référence" \
  --output cloned.wav

# Upload puis utilisation
python voice_cloning_client.py \
  --api-url http://localhost:8091 \
  --upload --audio-file ./reference.wav \
  --voice-name "ma_voix" --ref-text "Transcription"

python voice_cloning_client.py \
  --api-url http://localhost:8091 \
  --text "Bonjour, utilisez ma voix." \
  --voice "ma_voix" --output result.wav

# Gérer les voix
python voice_cloning_client.py --api-url http://localhost:8091 --list-voices
python voice_cloning_client.py --api-url http://localhost:8091 --delete-voice "ma_voix"
```

### Paramètres du modèle

| Paramètre | Description |
|-----------|-------------|
| `ref_audio` | Audio de référence (base64 data URL, URL HTTP, ou chemin local `file://`) |
| `ref_text` | Transcription exacte de l'audio de référence (améliore la qualité) |
| `voice` | Nom d'une voix uploadée ou intégrée |
| `language` | Code langue (ex: `"French"`, `"English"`, `"Auto"`) |
| `instructions` | Instructions de style vocal (ex: `"female, low pitch, warm tone"`) |

**Limites :** audio de référence entre 1s et 30s.

## Docker

```bash
cp .env.example .env
nano .env

chmod +x docker-run.sh
./docker-run.sh
```

## systemd example

```ini
[Unit]
Description=OmniVoice OpenAI-compatible TTS API
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/api-tts-omnivoice
ExecStart=/bin/bash -lc 'source /opt/api-tts-omnivoice/run.sh 0.0.0.0 8091'
Restart=always
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
```

## H100 / DGX Spark notes

Start conservative:

```bash
GPU_MEMORY_UTILIZATION=0.50
DTYPE=float16
MAX_MODEL_LEN=4096
```

If stable on H100:

```bash
GPU_MEMORY_UTILIZATION=0.70
```

If OOM on DGX Spark:

```bash
GPU_MEMORY_UTILIZATION=0.35
```

## Debug version mismatch

```bash
source ~/venv/api-tts-omnivoice/bin/activate

python - <<'PY'
import vllm, sys, pkgutil

print("vLLM:", vllm.__version__)
print("vLLM path:", vllm.__file__)
print("Python:", sys.executable)

import vllm.inputs
print("vllm.inputs path:", vllm.inputs.__file__)
print("vllm.inputs modules:", [m.name for m in pkgutil.iter_modules(vllm.inputs.__path__)])

from vllm.inputs.data import TokensPrompt
print("OK: TokensPrompt")

import vllm_omni
print("OK: vLLM-Omni")
PY
```
