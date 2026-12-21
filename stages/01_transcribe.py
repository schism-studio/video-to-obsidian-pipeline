"""
Stage 1: Speech Transcription Worker
Uses faster-whisper (large-v3) on GPU with Voice Activity Detection (VAD).
Saves outputs to: artifacts/{stem}/{stem}.transcript.txt
Exits with code 2 if any requested clip failed or was not found.
"""

import sys
import json
import argparse
from pathlib import Path
from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def format_timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 100)
    return f"{minutes:02d}:{secs:02d}.{millis:02d}"


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Transcribe audio using faster-whisper")
    parser.add_argument("--video", action="append", required=True, help="Video file path(s) to process")
    args = parser.parse_args()

    cfg = load_config()
    paths_cfg = cfg.get("paths", {})
    whisper_cfg = cfg.get("models", {}).get("whisper", {})

    artifacts_root = Path(paths_cfg.get("artifacts_dir", "artifacts"))
    artifacts_dir = artifacts_root if artifacts_root.is_absolute() else (BASE_DIR / artifacts_root)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model_size = whisper_cfg.get("model_size", "large-v3")
    compute_type = whisper_cfg.get("compute_type", "float16")
    device = whisper_cfg.get("device", "cuda")
    vad_filter = whisper_cfg.get("vad_filter", True)
    vad_min_silence = whisper_cfg.get("vad_min_silence_ms", 500)

    print("=" * 65)
    print("[Stage 1 Worker] Speech Transcription")
    print(f"Model:        {model_size} ({device.upper()} / {compute_type})")
    print(f"VAD Filter:   {vad_filter} (min silence: {vad_min_silence}ms)")
    print(f"Videos Queue: {len(args.video)}")
    print(f"Artifacts:    {artifacts_dir}")
    print("=" * 65)

    print(f"\n--> Loading faster-whisper ({model_size}) onto GPU...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    failed = []

    for vid_str in args.video:
        vid_path = Path(vid_str)
        if not vid_path.exists():
            print(f"Warning: File not found: {vid_path}. Skipping.")
            failed.append(vid_path.name)
            continue

        stem = vid_path.stem
        clip_artifacts_dir = artifacts_dir / stem
        clip_artifacts_dir.mkdir(parents=True, exist_ok=True)

        out_timestamped = clip_artifacts_dir / f"{stem}.transcript.txt"
        out_plain = clip_artifacts_dir / f"{stem}.plain_text.txt"

        print(f"\nProcessing: {vid_path.name}")
        try:
            segments, info = model.transcribe(
                str(vid_path),
                beam_size=5,
                vad_filter=vad_filter,
                vad_parameters=dict(min_silence_duration_ms=vad_min_silence)
            )

            detected_lang = info.language.upper()
            lang_prob = info.language_probability * 100
            print(f"  Detected Language: {detected_lang} ({lang_prob:.1f}% confidence)")

            transcript_lines = []
            plain_text_lines = []

            for seg in segments:
                ts_start = format_timestamp(seg.start)
                ts_end = format_timestamp(seg.end)
                text = seg.text.strip()
                transcript_lines.append(f"[{ts_start} -> {ts_end}] {text}")
                plain_text_lines.append(text)

            if transcript_lines:
                out_timestamped.write_text("\n".join(transcript_lines), encoding="utf-8")
                out_plain.write_text(" ".join(plain_text_lines), encoding="utf-8")
                print(f"  [Saved] {out_timestamped.name} ({len(transcript_lines)} segments)")
            else:
                out_timestamped.write_text("[No audible speech detected]", encoding="utf-8")
                out_plain.write_text("[No audible speech detected]", encoding="utf-8")
                print("  [Saved] No audible speech detected in video.")

        except Exception as e:
            print(f"  Error transcribing {vid_path.name}: {e}")
            failed.append(vid_path.name)

    if failed:
        print(f"\nStage 1 finished with {len(failed)} failed clip(s): {', '.join(failed)}")
        sys.exit(2)

    print("\nStage 1 transcription worker completed successfully.")


if __name__ == "__main__":
    main()
