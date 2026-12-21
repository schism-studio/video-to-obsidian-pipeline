# Installation

This guide assumes Windows 10/11 and an NVIDIA GPU. The pinned dependencies target CUDA 12.1.

## 1. Prerequisites

- **NVIDIA driver** recent enough for CUDA 12.1. Run `nvidia-smi` in PowerShell; it should list your GPU.
- **Python 3.11** (the project was developed on 3.11.9). Check with `python --version`.
- **Git**, to clone the repo.
- **FFmpeg is not required** by the scripts directly, but videos must be readable by OpenCV and faster-whisper (`.mp4`, `.mov`, `.mkv`, `.webm`).

## 2. Clone and create a virtual environment

```powershell
git clone https://github.com/schism-studio/video-to-obsidian-pipeline.git
cd video-to-obsidian-pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

## 3. Install PyTorch first, then the rest

Order matters. Install the CUDA build of PyTorch from its own index **before** `requirements.txt`, otherwise pip may pull a CPU-only build.

```powershell
pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 4. Verify the GPU is visible

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

You want `True` and your GPU name. If you see `False`, see [Troubleshooting](TROUBLESHOOTING.md).

## 5. Create your config

`config.json` holds your local paths, so it is not in the repository. Start from the template:

```powershell
Copy-Item config.example.json config.json
python run.py config videos "D:\path\to\your\videos"
python run.py config show
```

Relative paths in `config.json` are resolved from the project folder. `artifacts_dir`, `vault_catalog_dir` and `stages_dir` can stay as they are.

## 6. Optional extras

- **`wordfreq`** (`pip install wordfreq`): lets Stage 2's verifier recognise ordinary English words as evidence, so fewer correct lines get a `?`. It is optional; Stage 2 prints a note if it is missing.
- **Known names** (`known_names.txt`, one name per line): names the OCR verifier should always trust. Setting `paths.obsidian_vault_dir` in `config.json` also makes your existing note titles count as known names.

## 7. First run and model downloads

Models are downloaded from Hugging Face the first time each stage needs them and cached in your Hugging Face cache folder (by default `%USERPROFILE%\.cache\huggingface\hub`). Expect a long first run.

| Stage | Model |
|---|---|
| 1 | `Systran/faster-whisper-large-v3` |
| 2 | `microsoft/Florence-2-large` |
| 3 | `Qwen/Qwen2.5-VL-7B-Instruct` |
| 4 | `Qwen/Qwen2.5-14B-Instruct` |

Start with a one-video test that touches nothing permanent:

```powershell
python run.py --sample 1 --vault "D:\path\to\Vault\Reels"
```

To check the setup without launching any model, add `--dry-run`.

## Updating

```powershell
git pull
pip install -r requirements.txt
```

To fetch newer model revisions when the update check reports them: `python run.py --update-models`.
