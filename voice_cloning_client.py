#!/usr/bin/env python3
"""Client demonstrating OmniVoice voice cloning via the OpenAI-compatible API.

Two methods are supported:
  1. INLINE: Send reference audio as base64 in each /v1/audio/speech request.
  2. UPLOAD: Upload a voice once with POST /v1/audio/voices, then reuse by name.

Usage:
    # Basic TTS (no voice cloning)
    python voice_cloning_client.py --api-url http://localhost:8091 \
        --text "Bonjour, ceci est un test."

    # Inline voice cloning (base64)
    python voice_cloning_client.py --api-url http://localhost:8091 \
        --text "Bonjour, parlez comme dans l'exemple." \
        --ref-audio ./reference.wav --ref-text "Transcription de la référence"

    # Upload a voice once, then use it
    python voice_cloning_client.py --api-url http://localhost:8091 \
        --upload --audio-file ./reference.wav --voice-name "my_voice" \
        --ref-text "Transcription de la référence"

    # Use an uploaded voice
    python voice_cloning_client.py --api-url http://localhost:8091 \
        --text "Bonjour, utilisez ma voix personnalisée." \
        --voice "my_voice"

    # List uploaded voices
    python voice_cloning_client.py --api-url http://localhost:8091 --list-voices

    # Delete an uploaded voice
    python voice_cloning_client.py --api-url http://localhost:8091 \
        --delete-voice "my_voice"
"""

import argparse
import base64
import os
import sys

import httpx


def read_file_as_base64(filepath: str) -> str:
    """Read a local file and return its base64 data URL."""
    with open(filepath, "rb") as f:
        data = f.read()
    mime = "audio/wav"
    if filepath.endswith(".mp3"):
        mime = "audio/mpeg"
    elif filepath.endswith(".flac"):
        mime = "audio/flac"
    elif filepath.endswith(".ogg"):
        mime = "audio/ogg"
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def basic_tts(api_url: str, api_key: str, text: str, output: str = "output.wav") -> None:
    """Generate speech with default voice."""
    payload = {
        "model": "k2-fsa/OmniVoice",
        "input": text,
        "voice": "default",
        "response_format": "wav",
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    print(f"==> Generating speech with default voice...")
    print(f"    Text: {text}")

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{api_url}/v1/audio/speech", json=payload, headers=headers)

    if resp.status_code != 200:
        print(f"ERROR: {resp.status_code} — {resp.text}")
        sys.exit(1)

    with open(output, "wb") as f:
        f.write(resp.content)
    size_kb = len(resp.content) / 1024
    print(f"OK: Saved to {output} ({size_kb:.1f} KB)")


def inline_voice_clone(
    api_url: str, api_key: str, text: str, ref_audio: str, ref_text: str, output: str = "cloned.wav"
) -> None:
    """Voice cloning via inline reference audio (base64)."""
    ref_b64 = read_file_as_base64(ref_audio)
    payload = {
        "model": "k2-fsa/OmniVoice",
        "input": text,
        "voice": "default",
        "ref_audio": ref_b64,
        "ref_text": ref_text,
        "response_format": "wav",
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    print(f"==> Voice cloning (inline)...")
    print(f"    Text: {text}")
    print(f"    Ref audio: {ref_audio} ({os.path.getsize(ref_audio)} bytes)")
    print(f"    Ref text: {ref_text}")

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{api_url}/v1/audio/speech", json=payload, headers=headers)

    if resp.status_code != 200:
        print(f"ERROR: {resp.status_code} — {resp.text}")
        sys.exit(1)

    with open(output, "wb") as f:
        f.write(resp.content)
    size_kb = len(resp.content) / 1024
    print(f"OK: Saved cloned speech to {output} ({size_kb:.1f} KB)")


def upload_voice(
    api_url: str, api_key: str, audio_file: str, voice_name: str, ref_text: str | None = None
) -> None:
    """Upload a voice for persistent use."""
    with open(audio_file, "rb") as f:
        audio_data = f.read()

    files = {"audio_sample": (os.path.basename(audio_file), audio_data, "audio/wav")}
    data = {
        "consent": "I have permission to use this voice for cloning",
        "name": voice_name,
    }
    if ref_text:
        data["ref_text"] = ref_text

    headers = {"Authorization": f"Bearer {api_key}"}
    print(f"==> Uploading voice '{voice_name}'...")
    print(f"    Audio: {audio_file} ({len(audio_data)} bytes)")
    if ref_text:
        print(f"    Ref text: {ref_text}")

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{api_url}/v1/audio/voices", files=files, data=data, headers=headers)

    if resp.status_code != 200:
        print(f"ERROR: {resp.status_code} — {resp.text}")
        sys.exit(1)

    result = resp.json()
    print(f"OK: Voice '{voice_name}' uploaded successfully.")
    print(f"    Consent: {result['voice'].get('consent')}")
    print(f"    File size: {result['voice'].get('file_size')} bytes")


def use_uploaded_voice(
    api_url: str, api_key: str, voice_name: str, text: str, output: str = "uploaded_voice.wav"
) -> None:
    """Generate speech using an uploaded/persisted voice."""
    payload = {
        "model": "k2-fsa/OmniVoice",
        "input": text,
        "voice": voice_name,
        "response_format": "wav",
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    print(f"==> Generating speech with uploaded voice '{voice_name}'...")
    print(f"    Text: {text}")

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{api_url}/v1/audio/speech", json=payload, headers=headers)

    if resp.status_code != 200:
        print(f"ERROR: {resp.status_code} — {resp.text}")
        sys.exit(1)

    with open(output, "wb") as f:
        f.write(resp.content)
    size_kb = len(resp.content) / 1024
    print(f"OK: Saved to {output} ({size_kb:.1f} KB)")


def list_voices(api_url: str, api_key: str) -> None:
    """List built-in and uploaded voices."""
    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(f"{api_url}/v1/audio/voices", headers=headers)

    if resp.status_code != 200:
        print(f"ERROR: {resp.status_code} — {resp.text}")
        sys.exit(1)

    data = resp.json()
    voices = data.get("voices", [])
    uploaded = data.get("uploaded_voices", [])

    print(f"\n=== Built-in voices ({len(voices)}) ===")
    for v in sorted(voices):
        print(f"  • {v}")

    print(f"\n=== Uploaded voices ({len(uploaded)}) ===")
    if not uploaded:
        print("  (none)")
    for v in uploaded:
        info = f"  • {v['name']}"
        if v.get("ref_text"):
            info += f" [ref_text: {v['ref_text'][:50]}...]"
        if v.get("speaker_description"):
            info += f" [{v['speaker_description']}]"
        print(info)
    print()


def delete_voice(api_url: str, api_key: str, voice_name: str) -> None:
    """Delete an uploaded voice."""
    headers = {"Authorization": f"Bearer {api_key}"}
    print(f"==> Deleting voice '{voice_name}'...")

    with httpx.Client(timeout=30.0) as client:
        resp = client.delete(f"{api_url}/v1/audio/voices/{voice_name}", headers=headers)

    if resp.status_code == 200:
        print(f"OK: Voice '{voice_name}' deleted.")
    else:
        print(f"ERROR: {resp.status_code} — {resp.text}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="OmniVoice Voice Cloning Client")
    parser.add_argument("--api-url", default="http://localhost:8091", help="API base URL")
    parser.add_argument("--api-key", default="", help="API key (leave empty if auth disabled)")
    parser.add_argument("--text", help="Text to synthesize")

    # Voice cloning options
    parser.add_argument("--ref-audio", help="Reference audio file for inline voice cloning")
    parser.add_argument("--ref-text", help="Transcription of reference audio")
    parser.add_argument("--voice", help="Voice name (built-in or uploaded)")

    # Upload / manage voices
    parser.add_argument("--upload", action="store_true", help="Upload a new voice")
    parser.add_argument("--audio-file", help="Audio file to upload (--upload)")
    parser.add_argument("--voice-name", help="Name for the uploaded voice (--upload)")
    parser.add_argument("--list-voices", action="store_true", help="List available voices")
    parser.add_argument("--delete-voice", help="Delete an uploaded voice by name")

    parser.add_argument("--output", default="output.wav", help="Output file path")

    args = parser.parse_args()

    # Validate required args
    if not args.list_voices and not args.delete_voice and not args.upload and not args.text:
        parser.print_help()
        sys.exit(1)

    api_url = args.api_url.rstrip("/")
    api_key = args.api_key

    if args.list_voices:
        list_voices(api_url, api_key)
        return

    if args.delete_voice:
        delete_voice(api_url, api_key, args.delete_voice)
        return

    if args.upload:
        if not args.audio_file or not args.voice_name:
            print("ERROR: --upload requires --audio-file and --voice-name")
            sys.exit(1)
        upload_voice(api_url, api_key, args.audio_file, args.voice_name, args.ref_text)
        return

    # Generate speech
    if args.ref_audio and args.ref_text:
        # Inline voice cloning
        inline_voice_clone(api_url, api_key, args.text, args.ref_audio, args.ref_text, args.output)
    elif args.voice:
        # Use uploaded/built-in voice
        use_uploaded_voice(api_url, api_key, args.voice, args.text, args.output)
    else:
        # Default voice
        basic_tts(api_url, api_key, args.text, args.output)


if __name__ == "__main__":
    main()
