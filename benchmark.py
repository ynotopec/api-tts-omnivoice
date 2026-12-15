"""Measure sequential WAV synthesis on a trusted local OmniVoice server."""
import argparse
import http.client
import io
import json
import os
from pathlib import Path
import statistics
import time
import wave


def synthesize(host, port, payload, key):
    conn = http.client.HTTPConnection(host, port, timeout=120)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/audio/speech", payload, headers)
        response = conn.getresponse()
        audio = response.read()
        return response.status, audio, time.perf_counter() - start
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--text", default="Bonjour, ceci est un test de synthèse vocale.")
    parser.add_argument("--output", type=Path, help="Save the final WAV for listening")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    key = os.getenv("VLLM_API_KEY") or os.getenv("API_KEY")
    if os.getenv("API_KEY_FILE"):
        key = Path(os.environ["API_KEY_FILE"]).read_text().rstrip("\n")
    if not key:
        parser.error("Set API_KEY_FILE, VLLM_API_KEY or API_KEY")
    payload = json.dumps({
        "model": os.getenv("MODEL_ID", "k2-fsa/OmniVoice"),
        "input": args.text, "voice": "default", "response_format": "wav",
    }).encode()
    status, _, _ = synthesize(args.host, args.port, payload, None)
    if status != 401:
        raise SystemExit(f"Anonymous request returned HTTP {status}, expected 401")
    times, ratios = [], []
    for i in range(args.runs + 1):
        status, audio, elapsed = synthesize(args.host, args.port, payload, key)
        if status != 200:
            raise SystemExit(f"Authenticated request returned HTTP {status}")
        with wave.open(io.BytesIO(audio), "rb") as wav:
            size = wav.getnchannels() * wav.getsampwidth()
            frames = len(wav.readframes(wav.getnframes())) // size
            if not frames or frames != wav.getnframes():
                raise SystemExit("Empty or truncated WAV")
            duration = frames / wav.getframerate()
        ratio = elapsed / duration
        print(f"{i or 'warmup'} latency={elapsed:.3f}s audio={duration:.3f}s RTF={ratio:.3f}")
        if i:
            times.append(elapsed)
            ratios.append(ratio)
    print(f"median latency={statistics.median(times):.3f}s RTF={statistics.median(ratios):.3f}")
    if args.output:
        args.output.write_bytes(audio)


if __name__ == "__main__":
    main()
