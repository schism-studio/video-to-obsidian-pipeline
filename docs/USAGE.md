# Usage

All commands are run from the project folder with the virtual environment active.

## The basic run

```powershell
python run.py --vault "D:\Obsidian\MyVault\Reels"
```

1. Videos are read from `paths.videos_dir` (in place, never copied).
2. You choose a preset for this run (see below).
3. Stages 1 to 4 run for every video.
4. Notes and images are built in a staging folder, then published to your vault folder.

A final vault folder is required on every run. Without `--vault` you are asked; pressing Enter reuses the folder you used last. With `-y` there is no prompt, so `--vault` is mandatory.

The vault folder is checked first: *new* (will be created), *existing* (will be updated), or *invalid* (a file, an unknown drive, not writable, or inside the project folder).

## Choosing videos

| Goal | Command |
|---|---|
| Save the default videos folder | `python run.py config videos "D:\Clips"` |
| Use another folder once | `python run.py --videos-dir "D:\Other" --vault ...` |
| Include subfolders | add `--recursive` |
| One specific file | `python run.py --video "clip.mp4" --vault ...` |
| Only one stage | `python run.py --stage 2 --vault ...` (stages are numbered 1 to 4) |

Supported extensions: `.mp4`, `.mov`, `.mkv`, `.webm`. Two videos with the same file name are refused, because their outputs would overwrite each other. Files ending in `.part` (incomplete downloads) are skipped.

## Presets

At the start of an interactive run you pick one. Presets are applied in memory for that run only; `config.json` is restored afterwards.

| Choice | Best for | What it sets |
|---|---|---|
| 1. Short-Form Reel / TikTok (9:16) | Vertical clips | OCR every 0.5 s, 7% minimum text height, 4 keyframes, 1800 max tokens |
| 2. Long-Form YouTube / Tutorial (16:9) | Horizontal tutorials | OCR every 1.5 s, 5% minimum text height, 8 keyframes, 2200 max tokens |
| 3. Audio / Podcast / Talking Head | Speech-centric clips | OCR every 3.0 s, no still-image extraction, 4 keyframes, 2200 max tokens |
| Enter | Keep your settings | Uses `config.json` exactly as saved |
| 5 | Review settings first | Opens the settings menu |

Skip the prompt with `--profile 1`, `--profile 2`, `--profile 3`, `--profile keep`, or `--profile <saved-preset-name>`.

## Safe testing

- `--sample N` processes N evenly spaced videos into `test_runs/<timestamp>/`. Your real artifacts and vault are not touched.
- `--dry-run` shows which stages would run and launches no worker.
- `--force` recomputes outputs even when valid ones already exist. Without it, valid outputs are skipped, so re-running is cheap.

## How publishing protects your vault

Notes are first written to a staging folder. Then the publisher compares each file with what is already in your vault:

- **New** files are added.
- **Identical** files are left alone.
- **Changed notes** follow `--on-conflict`:

| Value | Behaviour |
|---|---|
| `ask` (default) | Prompts: overwrite, skip, keep both, or cancel |
| `overwrite` | Replace the note |
| `skip` | Leave the existing note |
| `rename` | Save the new one as `Name (2).md` |

Every replaced file is copied first to `_backups/vault/<timestamp>/`. If you cancel, nothing in the vault changes and the staged files are kept. Your own text in a note is only safe from replacement if you choose `skip` or `rename`, so use those if you add manual analysis to generated notes.

## Settings from the command line

```powershell
python run.py config                              # interactive menu
python run.py config show --changed               # only values that differ from defaults
python run.py config set florence.sample_interval_sec=1.0
python run.py config reset florence               # or one key, or "all"
python run.py config save mypreset                # save current settings as a preset
python run.py config load mypreset
python run.py config presets                      # list built-in and saved presets
python run.py config vault "D:\Vault\Reels"       # check a folder without saving or creating it
python run.py --set whisper.compute_type=int8 ... # one run only, nothing saved
```

Every change made through `config` backs up your previous `config.json` to `_backups/config/`.

## Run records

Each real run writes a manifest to `artifacts/_runs/run_<timestamp>.json` with the settings used, the videos, per-stage results and publish counts. The console ends with a summary table: `OK`, `WARN` (output degraded), `SKIP` (already valid) or `FAIL`.

## Reviewing OCR

After Stage 2, open `artifacts/<stem>/<stem>.florence_ocr_review.txt` for lines marked `?`. To fix one, add a line to `<stem>.florence_ocr_corrections.txt` in the form `wrong text, right text` (one correction per line) and re-run Stage 2 with `--from-raw`. See [How it works](HOW-IT-WORKS.md#ocr-accuracy-design).
