"""model_check.py - silent model update check for the reels pipeline (v1).

Called by run.py before any stage starts. Prints NOTHING unless a model has a newer
revision on the Hugging Face Hub than the copy in your local cache.

How it works (simple hash comparison):
  local  = commit hash in <hf cache>/models--ORG--NAME/refs/main
  remote = HfApi().model_info(repo).sha            (network, short timeout)
The remote hash is looked up at most once per 24 h (stored in _cache/model_check.json).
Between lookups, a pending update keeps being reported until you download it.
It never downloads anything unless you run:  python run.py --update-models
Any error (offline, timeout, odd cache layout) is swallowed so it can never break a run.
"""

import json
import os
import time
from pathlib import Path

CHECK_EVERY_SEC = 24 * 3600
TIMEOUT_SEC = 4.0

WHISPER_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin",
                    "tokenizer.json", "vocabulary.*"]


def model_repos(cfg: dict) -> dict:
    """label -> repo id, read from config.json with the same defaults the stages use."""
    models = (cfg or {}).get("models", {})
    whisper_size = models.get("whisper", {}).get("model_size", "large-v3")
    whisper_repo = whisper_size if "/" in whisper_size else f"Systran/faster-whisper-{whisper_size}"
    return {
        "Stage 1 Whisper": whisper_repo,
        "Stage 2 Florence-2": models.get("florence", {}).get("model_id", "microsoft/Florence-2-large"),
        "Stage 3 Qwen2.5-VL": models.get("qwen_vl", {}).get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct"),
        "Stage 4 Qwen2.5 synthesis": models.get("qwen_synthesis", {}).get("model_id", "Qwen/Qwen2.5-14B-Instruct"),
    }


def hub_cache_dir() -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return Path(HF_HUB_CACHE)
    except Exception:
        home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
        return Path(os.environ.get("HF_HUB_CACHE") or Path(home) / "hub")


def local_sha(repo: str, cache_dir: Path):
    ref = cache_dir / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    try:
        value = ref.read_text(encoding="utf-8").strip()
        return value or None
    except Exception:
        return None


def remote_sha(repo: str):
    from huggingface_hub import HfApi
    return HfApi().model_info(repo, timeout=TIMEOUT_SEC).sha


def _load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(path: Path, state: dict):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass


def find_updates(cfg: dict, base_dir: Path, now: float = None, cache_dir: Path = None, fetch=None) -> list:
    """Return [(label, repo, local_sha, remote_sha)] for models with a newer revision."""
    now = time.time() if now is None else now
    cache_dir = cache_dir or hub_cache_dir()
    fetch = fetch or remote_sha
    state_path = Path(base_dir) / "_cache" / "model_check.json"
    state = _load_state(state_path)
    repos = model_repos(cfg)
    remotes = dict(state.get("remote", {}))

    if now - float(state.get("checked", 0)) >= CHECK_EVERY_SEC:
        fresh, any_ok = {}, False
        for label, repo in repos.items():
            try:
                fresh[repo] = fetch(repo)
                any_ok = True
            except Exception:
                if repo in remotes:
                    fresh[repo] = remotes[repo]
        if any_ok:
            remotes.update(fresh)
            _save_state(state_path, {"checked": now, "remote": remotes})

    updates = []
    for label, repo in repos.items():
        local, remote = local_sha(repo, cache_dir), remotes.get(repo)
        if local and remote and local != remote:
            updates.append((label, repo, local, remote))
    return updates


def download_updates(updates: list):
    from huggingface_hub import snapshot_download
    for label, repo, _, _ in updates:
        print(f"[Model update] downloading {repo} ...")
        kwargs = {"allow_patterns": WHISPER_PATTERNS} if repo.startswith("Systran/") else {}
        snapshot_download(repo, **kwargs)
    print("[Model update] done.")


def preflight(cfg: dict, base_dir, update: bool = False, skip: bool = False):
    """Called from run.py. Silent unless an update exists. Never raises."""
    try:
        if skip or os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
            return []
        updates = find_updates(cfg, Path(base_dir))
        if updates and update:
            download_updates(updates)
            for label, repo, _, remote in updates:
                state_path = Path(base_dir) / "_cache" / "model_check.json"
                state = _load_state(state_path)
                state.setdefault("remote", {})[repo] = remote
                _save_state(state_path, state)
            return []
        for label, repo, local, remote in updates:
            print(f"[Model update available] {label}: {repo}  ({local[:7]} -> {remote[:7]})")
        if updates:
            print("  Download with: python run.py --update-models   (silence once: --no-model-check)\n")
        return updates
    except Exception:
        return []
