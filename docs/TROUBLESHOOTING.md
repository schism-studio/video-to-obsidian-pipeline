# Troubleshooting

## `torch.cuda.is_available()` is `False`

You most likely have a CPU-only PyTorch. Reinstall the CUDA build **before** the other requirements:

```powershell
pip uninstall -y torch torchaudio torchvision
pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

Also check that `nvidia-smi` works and your driver supports CUDA 12.1.

## Out of GPU memory

- Stage 1: set `whisper.compute_type` to `int8_float16` or `int8`, or use a smaller `whisper.model_size`.
- Stage 3: lower `qwen_vl.num_keyframes` or `qwen_vl.max_pixels`.
- Close other GPU programs (games, other models) while the pipeline runs.
- Stage 4 already runs in 4-bit; a 14B model still needs a sizeable GPU.

## Notes are cut off or the console shows a WARN

If the summary table says the model reply was not valid JSON, the output was probably truncated. Raise `qwen_synthesis.max_new_tokens` (up to 4096) and re-run with `--force --stage 4`.

## "A final vault folder is required"

Every run needs a destination. Pass `--vault "PATH"`, or run without `-y` to be asked. The folder cannot be inside the project folder.

## Obsidian does not show the notes

Notes are written wherever you point `--vault`, but Obsidian only indexes folders inside an opened vault. The runner warns when no `.obsidian` folder exists at or above the target.

## "These videos share a file name"

Outputs are keyed by file name, so two videos called `clip.mp4` in different folders would overwrite each other. Rename one, or point `--videos-dir` at a narrower folder.

## A file is skipped as an incomplete download

Names ending in `.part` are skipped. Stage 2 also warns about unmerged yt-dlp format streams (names like `name.f137.mp4`); merge the audio and video first.

## "Video ended early" in Stage 2

The file is truncated or damaged. No outputs are written for it. Re-download or repair it.

## Stage 2 says no Stage 1 transcript was found

Transcript-based verification and caption alignment are skipped. Run Stage 1 first (a normal run does this automatically).

## Too many lines marked `?`

Install `wordfreq`, add trusted names to `known_names.txt`, or set `paths.obsidian_vault_dir` so your existing note titles count as known. Fix specific lines in the corrections file.

## A real overlay was dropped, or a caption leaked through

Re-run Stage 2 with `--from-raw --explain`. The explain file lists why each line was dropped, merged, or moved, and the signals behind each decision. `--keep-captions`, `--keep-scene-text` and `--no-motion-gate` switch the filters off.

## `config.json` changed after a crash

If a run is interrupted, the runner restores `config.json` from `config.json.run-backup` on the next launch and prints a notice. Older versions are in `_backups/config/`.

## "[Model update available]" appears

A newer revision of one of your models exists on Hugging Face. Run `python run.py --update-models` to download it, or `--no-model-check` to ignore it for one run.

## PowerShell paths with brackets

Video names containing `[` or `]` break wildcard matching. Use `-LiteralPath` with PowerShell cmdlets when handling such files.
