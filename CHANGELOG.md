# Changelog

## Unreleased

- Documentation: full README and guides (install, usage, configuration, how it works, categories, troubleshooting).
- Added `config.example.json`, `LICENSE` (MIT) and issue templates.

## 0.1.1 beta

- Public release of the pipeline: four stages (Whisper, Florence-2, Qwen2.5-VL, Qwen2.5-14B synthesis) and the `run.py` orchestrator.
- **Orchestrator v0.4:** user-chosen vault folder on every run, staged publishing with `--on-conflict` (ask, overwrite, skip, rename) and automatic backups; videos read in place with `--videos-dir` and `--recursive`.
- **Settings without editing JSON:** `config` menu and subcommands, `--set` one-run overrides, saved presets.
- **Runner:** per-video output verification, failed videos dropped from later stages, run manifests, `--sample`, `--dry-run`, `--force`.
- **Stage 2 v12.3:** two-pass OCR with name-aware filtering, caption and scene-text separation, motion gate, watermark handling, evidence-based verification with `?` marks and review files, `--from-raw` re-runs.
- **Model update check** (`model_check.py`): once-a-day silent comparison of cached model revisions with Hugging Face, `--update-models` and `--no-model-check`.
- Updated categories with clearer definitions for comedy and satire.
