# video-to-obsidian-pipeline

A local, GPU-accelerated pipeline that turns short-form videos (Reels, TikToks, Shorts, tutorials, talking-head clips) into structured, linked notes for your [Obsidian](https://obsidian.md) vault.

Point it at a folder of videos. For each one it transcribes the speech, reads the on-screen text, looks at key frames, and writes a Markdown note with a summary, takeaways, resources, people, tools, and a timeline of claims. Everything runs on your own machine. Videos are read in place and never copied or uploaded.

> **Status:** v0.1.1 beta. Built and used on Windows 10/11 with an NVIDIA GPU. Expect rough edges and please open an issue if you hit one.

## What you get

For a video called `clip.mp4`, the pipeline produces:

- **A vault note** (`Descriptive Title.md`) with YAML front matter, an executive summary, key takeaways, further-exploration links, people, tools, media titles, dates, a claims timeline, extracted still images, and the full transcript and OCR logs at the bottom.
- **Per-video artifacts** under `artifacts/clip/`: transcript, OCR text, a visual-analysis JSON, and the final JSON the note is built from.
- **Review files** for anything the OCR was unsure about, so a wrong spelling never silently becomes a wrong wikilink.

## How it works

```mermaid
flowchart LR
    V[Video files] --> S1[Stage 1<br/>Whisper transcript]
    V --> S2[Stage 2<br/>Florence-2 OCR + stills]
    S2 --> S3[Stage 3<br/>Qwen2.5-VL visual analysis]
    S1 --> S4[Stage 4<br/>Qwen2.5-14B synthesis]
    S2 --> S4
    S3 --> S4
    S4 --> N[Obsidian note + final JSON]
```

| Stage | Script | Model | Output |
|---|---|---|---|
| 1. Transcription | `stages/01_transcribe.py` | faster-whisper `large-v3` | `{stem}.transcript.txt`, `{stem}.plain_text.txt` |
| 2. OCR and images | `stages/02_florence_ocr.py` | Florence-2 large | `{stem}.florence_ocr.txt`, still cards, review and explain files |
| 3. Visual analysis | `stages/03_visual_analysis.py` | Qwen2.5-VL-7B-Instruct | `{stem}.analysis.json` |
| 4. Synthesis | `stages/04_protocol_synthesis.py` | Qwen2.5-14B-Instruct (4-bit) | `{stem}.final.json` and the vault note |

`run.py` is the orchestrator. It launches each stage as a separate worker, verifies every output per video (exists, non-empty, fresh, valid JSON), and carries on with the remaining videos if one fails. Full details are in [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Requirements

- Windows 10 or 11 (the pinned requirements and paths are written for Windows)
- An NVIDIA GPU with CUDA 12.1 drivers
- Python 3.11
- Enough disk space for the models (several tens of GB in the Hugging Face cache)
- An Obsidian vault (or any folder for the `.md` notes)

## Quick start

```powershell
git clone https://github.com/schism-studio/video-to-obsidian-pipeline.git
cd video-to-obsidian-pipeline

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

Copy-Item config.example.json config.json
python run.py config videos "D:\path\to\your\videos"
python run.py --sample 1 --vault "D:\path\to\Vault\Reels"
```

The last command is a safe test: `--sample 1` processes one video into a scratch folder (`test_runs/`) and leaves your real artifacts and vault untouched. The first run downloads the models from Hugging Face, which takes a while.

When the test looks right, run for real:

```powershell
python run.py --vault "D:\path\to\Vault\Reels"
```

You will be asked to pick a preset (Short-form, Long-form, Podcast, or keep your `config.json` settings). Add `-y` to skip every prompt.

## Documentation

| Guide | What it covers |
|---|---|
| [Installation](docs/INSTALL.md) | Step-by-step setup, GPU check, first-run downloads |
| [Usage](docs/USAGE.md) | Everyday commands, presets, test runs, vault publishing and backups |
| [Configuration](docs/CONFIGURATION.md) | Every tunable setting, defaults and ranges, presets |
| [How it works](docs/HOW-IT-WORKS.md) | The four stages, artifacts, OCR accuracy design, failure handling |
| [Categories](docs/CATEGORIES.md) | Customising the topic and format taxonomy in `categories.txt` |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Common errors and fixes |
| [Example note](docs/EXAMPLE-NOTE.md) | What a finished note looks like |

## Design principles

- **Local first.** No cloud services; models run on your GPU.
- **Never overwrite silently.** Notes are built in a staging folder and published afterwards. Changed notes follow `--on-conflict`, and any replaced file is copied to `_backups/vault/<timestamp>/` first.
- **Evidence over guesses.** OCR is the spelling authority for names. Lines without independent evidence are marked `?` and kept for review, never altered or dropped.
- **Settings without editing JSON.** `python run.py config` gives you a menu, and `--set key=value` overrides one run without saving anything.

## Staying current

`model_check.py` quietly compares your cached model revisions with Hugging Face once a day and prints a notice only when a newer one exists. Update with `python run.py --update-models`, or skip the check with `--no-model-check`.

## Contributing

Bug reports and ideas are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
