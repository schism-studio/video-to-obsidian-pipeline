# Configuration

Settings live in `config.json` (copied from `config.example.json`). You can edit it by hand, but `python run.py config` is safer: it validates every value against its allowed range and keeps a backup of the previous file in `_backups/config/`.

```powershell
python run.py config show
```

prints every tunable setting with its current value, default and range. A `*` marks values that differ from the default.

## File layout

```json
{
  "paths":  { ... folders and optional helper files ... },
  "models": { "whisper": {}, "florence": {}, "qwen_vl": {}, "qwen_synthesis": {} },
  "stages": [ ... the four worker scripts ... ]
}
```

## Paths

| Key | Meaning |
|---|---|
| `videos_dir` | Folder the videos are read from (in place). Set with `config videos PATH`. |
| `artifacts_dir` | Per-video outputs, one subfolder per video. Default `artifacts`. |
| `vault_catalog_dir` | Where Stage 2 saves still images and review shots, and Stage 4 writes notes before publishing. Default `vault_catalog`. |
| `stages_dir` | Folder with the worker scripts. Default `stages`. |
| `last_vault_dir` | Written by the runner: the vault folder you used last. |
| `known_names_file` | Optional text file of trusted names, one per line. Default `known_names.txt`. |
| `scene_words_file` | Optional list of words that mark scene text (shirts, logos, signs). Default `scene_text_words.txt`. |
| `obsidian_vault_dir` | Optional. If set, existing note titles count as known names for OCR verification. |

Relative paths are resolved from the project folder.

## Tunable settings

These are the settings the menu and `config set` expose.

### Stage 1: Whisper

| Key | Default | Allowed | Notes |
|---|---|---|---|
| `whisper.model_size` | `large-v3` | tiny, base, small, medium, large-v2, large-v3 | Larger is more accurate and slower. |
| `whisper.compute_type` | `float16` | float16, int8_float16, int8 | The int8 variants use less VRAM. |
| `whisper.vad_filter` | `true` | true/false | Skips silence using voice activity detection. |
| `whisper.vad_min_silence_ms` | `500` | 100 to 5000 | Silence length that splits speech segments. |

### Stage 2: Florence-2 OCR and images

| Key | Default | Allowed | Notes |
|---|---|---|---|
| `florence.sample_interval_sec` | `0.5` | 0.1 to 10 | Seconds between frames read. Lower catches more text but is slower. |
| `florence.min_height_ratio` | `0.07` | 0.01 to 0.3 | Minimum text height as a share of the frame. Higher drops small text. |
| `florence.extract_embedded_images` | `true` | true/false | Save still images found inside the video (slide cards, artwork). |
| `florence.max_images_per_video` | `10` | 0 to 50 | Maximum stills saved per video. |

Stage 2 reads many more keys with sensible defaults (caption, scene-text, motion-gate, watermark and verification thresholds). They are documented in the table below and can be added to the `florence` block by hand; they are not shown in the menu.

| Key | Default | Purpose |
|---|---|---|
| `name_min_height_ratio` | 0.035 | Lower size gate for proper-noun-like lines |
| `min_persistence_samples` | 2 | Samples a line must appear in to be kept |
| `merge_window_sec` | 30 | Time window for merging variants of one line |
| `similarity_threshold` / `name_similarity_threshold` | 0.75 / 0.80 | How alike two reads must be to merge |
| `verify_enabled` | true | Mark unsupported lines `?` |
| `min_repeat_reads` | 3 | Identical fresh reads that count as evidence |
| `caption_filter_enabled` | true | Move burned-in captions to their own file |
| `caption_max_sec` / `caption_sticky_sec` / `caption_min_lines` | 3.5 / 6.0 / 6 | Caption detection tuning |
| `scene_text_filter_enabled` | true | Move shirt, logo and sign text to its own file |
| `scene_tilt_deg` / `scene_move_std` | 8.0 / 0.03 | Scene-text signals |
| `motion_gate_enabled` | true | Skip OCR on moving shots |
| `motion_diff_threshold` / `motion_heartbeat_sec` | 8.0 / 3.0 | Motion gate tuning |
| `watermark_frac` | 0.25 | Share of samples a steady line must appear in to count as a watermark |
| `pass2_interval_sec` | 2.0 | Spacing of the still-image scan |
| `frame_num_beams` / `card_num_beams` | 2 / 3 | Beam search width for frames and cards |
| `max_card_lines` / `max_review_shots` | 100 / 20 | Caps |

### Stage 3: Qwen2.5-VL

| Key | Default | Allowed | Notes |
|---|---|---|---|
| `qwen_vl.num_keyframes` | `4` | 1 to 16 | Frames shown to the model. More is slower and uses more VRAM. |
| `qwen_vl.min_pixels` | `16384` | 4096 to 1048576 | Smallest processed image size. |
| `qwen_vl.max_pixels` | `65536` | 4096 to 1048576 | Largest processed image size. |

### Stage 4: synthesis

| Key | Default | Allowed | Notes |
|---|---|---|---|
| `qwen_synthesis.max_new_tokens` | `1800` | 300 to 4096 | Maximum length of the generated note JSON. Too low truncates it. |

## Model IDs

Each model block accepts a `model_id` to swap in a different Hugging Face repository:

```json
"florence": { "model_id": "microsoft/Florence-2-large" },
"qwen_vl": { "model_id": "Qwen/Qwen2.5-VL-7B-Instruct" },
"qwen_synthesis": { "model_id": "Qwen/Qwen2.5-14B-Instruct" }
```

The model update check follows whatever IDs you set here.

## Presets

Built-in presets (1 to 3) are described in [Usage](USAGE.md#presets). To save your own:

```powershell
python run.py config save night-batch
python run.py --profile night-batch --vault "D:\Vault\Reels"
```

Saved presets are stored as JSON in the `presets/` folder. Names may use letters, numbers, `-` and `_`.

## One-off overrides

```powershell
python run.py --set florence.sample_interval_sec=1.0 --set qwen_vl.num_keyframes=6 --vault ...
```

Overrides apply to that run only. The effective settings are written into the run manifest.
