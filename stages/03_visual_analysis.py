"""
Stage 3: Visual Context Analysis Worker
Reads inputs from: artifacts/{stem}/{stem}.transcript.txt
Saves outputs to: artifacts/{stem}/{stem}.analysis.json
"""

import sys
import json
import argparse
import cv2
import torch
from pathlib import Path
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def extract_key_frames(video_path: Path, num_frames: int = 4, thumb_size: tuple = (256, 256)):
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            img.thumbnail(thumb_size, Image.Resampling.LANCZOS)
            frames.append(img)

    cap.release()
    return frames


def clean_json_response(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except Exception:
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                return json.loads(cleaned[start_idx:end_idx + 1])
            except Exception:
                pass
        return {"raw_output": raw_text}


def main():
    parser = argparse.ArgumentParser(description="Stage 3: Visual context analysis via Qwen2.5-VL-7B (4-bit)")
    parser.add_argument("--video", action="append", required=True, help="Video file path(s) to process")
    args = parser.parse_args()

    cfg = load_config()
    paths_cfg = cfg.get("paths", {})
    qwen_cfg = cfg.get("models", {}).get("qwen_vl", {})

    artifacts_root = Path(paths_cfg.get("artifacts_dir", "artifacts"))
    artifacts_dir = artifacts_root if artifacts_root.is_absolute() else (BASE_DIR / artifacts_root)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model_id = qwen_cfg.get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct")
    num_keyframes = qwen_cfg.get("num_keyframes", 4)
    min_pixels = qwen_cfg.get("min_pixels", 16384)
    max_pixels = qwen_cfg.get("max_pixels", 65536)
    attn_impl = qwen_cfg.get("attn_implementation", "sdpa")

    print("=" * 65)
    print(f"[Stage 3 Worker] Visual Context Analysis")
    print(f"Model:          {model_id} (4-bit NF4 / {attn_impl.upper()})")
    print(f"Videos Queue:   {len(args.video)}")
    print("=" * 65)

    print(f"\n--> Loading {model_id} (4-bit NF4) onto GPU...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        attn_implementation=attn_impl
    ).eval()

    for vid_str in args.video:
        vid_path = Path(vid_str)
        if not vid_path.exists():
            print(f"Warning: File not found: {vid_path}. Skipping.")
            continue

        stem = vid_path.stem
        clip_artifacts_dir = artifacts_dir / stem
        clip_artifacts_dir.mkdir(parents=True, exist_ok=True)

        out_analysis = clip_artifacts_dir / f"{stem}.analysis.json"
        ts_file = clip_artifacts_dir / f"{stem}.transcript.txt"

        transcript_text = "[No audible speech detected]"
        if ts_file.exists():
            transcript_text = ts_file.read_text(encoding="utf-8", errors="ignore").strip()

        print(f"\nProcessing Video: {vid_path.name}")
        keyframes = extract_key_frames(vid_path, num_frames=num_keyframes)

        if not keyframes:
            print(f"  Error: Could not extract frames from {vid_path.name}. Skipping.")
            continue

        prompt = (
            "You are an expert video cataloging assistant analyzing a short-form video.\n\n"
            f"AUDIO TRANSCRIPT:\n\"{transcript_text}\"\n\n"
            "TASK:\n"
            "Analyze the chronological keyframes alongside the audio transcript.\n"
            "Return valid JSON ONLY with the following keys:\n"
            "1. \"summary\": 2-3 sentence overview of what happens in the video.\n"
            "2. \"category\": Primary category (e.g., tutorial, tech, audio, vlog, gaming, music, meme).\n"
            "3. \"tags\": 4-6 specific topical keywords.\n"
            "4. \"visual_scene\": 1-2 sentences describing the physical setting, on-screen subjects, or UI shown.\n"
            "5. \"audio_role\": Brief description of how audio contributes (e.g., voiceover explanation, music only, sound demo).\n"
            "6. \"is_technical\": Boolean (true if video demonstrates software, code, gear, or technical workflows; false otherwise).\n\n"
            "Return valid JSON only. Do not include markdown codeblocks or conversational preamble."
        )

        content = [{"type": "image", "image": img} for img in keyframes]
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]
        text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to("cuda")

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=False
            )
            trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
            output = processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

        del inputs, generated_ids, trimmed, image_inputs, video_inputs
        torch.cuda.empty_cache()

        parsed_data = clean_json_response(output)
        out_analysis.write_text(json.dumps(parsed_data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [Saved] artifacts/{stem}/{out_analysis.name}")

    print("\nStage 3 visual analysis worker completed successfully.")


if __name__ == "__main__":
    main()
