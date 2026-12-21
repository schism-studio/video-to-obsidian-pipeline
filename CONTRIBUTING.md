# Contributing

Thanks for your interest. This is a small personal project, so a few guidelines keep things easy.

## Reporting a bug

Open an issue and include:

- Your GPU and driver version (`nvidia-smi`), Windows version, and Python version.
- The exact command you ran.
- The console output, especially the run summary table.
- For OCR problems, the relevant lines from `<stem>.florence_ocr_explain.txt` (run Stage 2 with `--explain`).

Please remove personal paths or private content before pasting.

## Suggesting an idea

Open a feature request describing the problem first, then the change you have in mind.

## Pull requests

- Keep each pull request focused on one change.
- Match the existing style: plain Python, no extra dependencies unless needed.
- If you change a setting, update `docs/CONFIGURATION.md`.
- If you change behaviour, add a line to `CHANGELOG.md`.
- Test with `python run.py --dry-run` and a `--sample 1` run before submitting.

## Scope

GUI work and automatic video downloading are intentionally out of scope for now.
