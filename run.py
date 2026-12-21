#!/usr/bin/env python3
r"""
Multi-Modal Video Catalog Orchestrator (Subfolder Artifacts Edition, v0.4)

Vault handling (v0.4):
  Every run needs a final Obsidian folder chosen by you: you are asked (or pass --vault).
  There is no built-in default inside the project; Enter reuses only the folder you last used.
  The folder is checked first: missing (will be created), existing (updated), or
  invalid (a file, unknown drive, not writable). Notes and images are built in a
  staging folder and published afterwards, so existing notes are never overwritten
  silently: changed notes follow --on-conflict (ask|overwrite|skip|rename), and any
  replaced file is first copied to _backups\vault\<timestamp>\.
    python run.py --vault "G:\Obsidian\MyVault\Reels"   this run only
    python run.py config vault [PATH]                   check the last-used folder, or any folder, without running
    python run.py config videos [PATH]                  show or save the folder your videos are read from (never copied)
    python run.py --videos-dir PATH [--recursive]       read videos from any folder for this run

Settings without editing config.json (v0.3):
    python run.py config                 interactive settings menu
    python run.py config show [--changed]
    python run.py config set florence.sample_interval_sec=1.0
    python run.py config reset florence  (or a single key, or 'all')
    python run.py config save NAME / load NAME / presets
    python run.py --set key=value        one run only, nothing is saved
    python run.py -y                     skip every prompt, use config.json as-is

Runner (v0.2):
  - Presets are applied in memory. config.json is restored after every run.
  - Every stage's output is verified per video (exists, non-empty, fresh, valid JSON).
  - A video that fails a stage is dropped from later stages; the rest continue.
  - --sample N (scratch test run), --dry-run, --profile keep.
  - A run manifest is written to <artifacts_dir>/_runs/run_<timestamp>.json.

Artifacts structure:
  artifacts/{stem}/
    {stem}.transcript.txt, {stem}.plain_text.txt
    {stem}.florence_ocr.txt, {stem}.florence_ocr_text.txt, {stem}.extracted_images.json
    {stem}.analysis.json, {stem}.final.json
"""

import os
import sys
import json
import copy
import time
import shutil
import hashlib
import tempfile
import argparse
import platform
import subprocess
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
CONFIG_BACKUP = BASE_DIR / "config.json.run-backup"
PRESET_DIR = BASE_DIR / "presets"
CONFIG_BACKUP_DIR = BASE_DIR / "_backups" / "config"

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
FAIL_STATES = {"missing", "empty", "stale", "invalid", "not-run"}

PROFILES = {
    "1": {
        "name": "Short-Form Reel / TikTok (Vertical 9:16)",
        "desc": "Fast 500ms OCR sampling, high 7% banner threshold, 4 keyframes, concise card summary.",
        "config_overrides": {
            "florence": {"sample_interval_sec": 0.50, "min_height_ratio": 0.070,
                         "extract_embedded_images": True, "max_images_per_video": 10},
            "qwen_vl": {"num_keyframes": 4},
            "qwen_synthesis": {"max_new_tokens": 1800}
        }
    },
    "2": {
        "name": "Long-Form YouTube / Tutorial (Horizontal 16:9)",
        "desc": "Relaxed 1.5s OCR sampling, 5% UI threshold, 8 keyframes, deep multi-step breakdown.",
        "config_overrides": {
            "florence": {"sample_interval_sec": 1.50, "min_height_ratio": 0.050,
                         "extract_embedded_images": True, "max_images_per_video": 10},
            "qwen_vl": {"num_keyframes": 8},
            "qwen_synthesis": {"max_new_tokens": 2200}
        }
    },
    "3": {
        "name": "Audio / Podcast / Talking Head (Speech-Centric)",
        "desc": "Sparse 3.0s OCR (skips image cropping), 4 keyframes, focus on transcript synthesis.",
        "config_overrides": {
            "florence": {"sample_interval_sec": 3.00, "min_height_ratio": 0.080,
                         "extract_embedded_images": False},
            "qwen_vl": {"num_keyframes": 4},
            "qwen_synthesis": {"max_new_tokens": 2200}
        }
    }
}


# ---------------------------------------------------------------- basics

def ask(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def is_interactive() -> bool:
    return sys.stdin.isatty()


def recover_config():
    """If a previous run died before restoring config.json, restore it now."""
    if CONFIG_BACKUP.exists():
        shutil.copy2(CONFIG_BACKUP, CONFIG_PATH)
        CONFIG_BACKUP.unlink()
        print("[Notice] Restored config.json from an interrupted previous run.")


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        print(f"Error: Configuration file not found at {CONFIG_PATH}")
        sys.exit(1)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def resolve_path(relative_or_abs_path: str) -> Path:
    p = Path(relative_or_abs_path)
    return p if p.is_absolute() else (BASE_DIR / p)


def backup_config() -> Path:
    CONFIG_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    dest = CONFIG_BACKUP_DIR / f"config.{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.json"
    shutil.copy2(CONFIG_PATH, dest)
    return dest


class ConfigOverride:
    """Workers read config.json from disk, so the effective config is written
    there for the duration of the run and the original is restored afterwards."""

    def __init__(self, base_cfg: dict, effective_cfg: dict):
        self.active = base_cfg != effective_cfg
        self.effective = effective_cfg

    def __enter__(self):
        if self.active:
            shutil.copy2(CONFIG_PATH, CONFIG_BACKUP)
            write_json(CONFIG_PATH, self.effective)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.active and CONFIG_BACKUP.exists():
            shutil.copy2(CONFIG_BACKUP, CONFIG_PATH)
            CONFIG_BACKUP.unlink()
        return False


# ---------------------------------------------------------------- settings table

def _spec(name, kind, default, desc, lo=None, hi=None, choices=None):
    return {"name": name, "kind": kind, "default": default, "desc": desc,
            "lo": lo, "hi": hi, "choices": choices}


# Only settings the workers actually read are listed here.
SETTING_GROUPS = [
    ("Stage 1 - Transcription (faster-whisper)", "whisper", [
        _spec("model_size", "choice", "large-v3", "Whisper model size. Larger is more accurate but slower.",
              choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"]),
        _spec("compute_type", "choice", "float16", "Numeric precision. int8 variants use less VRAM.",
              choices=["float16", "int8_float16", "int8"]),
        _spec("vad_filter", "bool", True, "Skip silent parts using voice activity detection."),
        _spec("vad_min_silence_ms", "int", 500, "Silence length that splits speech segments (ms).", lo=100, hi=5000),
    ]),
    ("Stage 2 - OCR and images (Florence-2)", "florence", [
        _spec("sample_interval_sec", "float", 0.5, "Seconds between frames read. Lower catches more text but is slower.", lo=0.1, hi=10),
        _spec("min_height_ratio", "float", 0.07, "Minimum text height as a share of frame. Higher drops small text.", lo=0.01, hi=0.3),
        _spec("extract_embedded_images", "bool", True, "Save still images found inside the video (slide cards, artwork)."),
        _spec("max_images_per_video", "int", 10, "Maximum still images saved per video.", lo=0, hi=50),
    ]),
    ("Stage 3 - Visual analysis (Qwen2.5-VL)", "qwen_vl", [
        _spec("num_keyframes", "int", 4, "Frames shown to the model. More is slower and uses more VRAM.", lo=1, hi=16),
        _spec("min_pixels", "int", 16384, "Smallest image size the model processes (pixels).", lo=4096, hi=1048576),
        _spec("max_pixels", "int", 65536, "Largest image size the model processes (pixels).", lo=4096, hi=1048576),
    ]),
    ("Stage 4 - Synthesis (Qwen2.5-14B)", "qwen_synthesis", [
        _spec("max_new_tokens", "int", 1800, "Maximum length of the generated note JSON. Too low truncates it.", lo=300, hi=4096),
    ]),
]

SPEC_INDEX = {f"{mk}.{sp['name']}": (label, mk, sp)
              for label, mk, specs in SETTING_GROUPS for sp in specs}


def range_text(sp: dict) -> str:
    if sp["kind"] == "choice":
        return "one of: " + ", ".join(sp["choices"])
    if sp["kind"] == "bool":
        return "true or false"
    return f"{sp['lo']} to {sp['hi']}"


def parse_value(sp: dict, text: str):
    t = str(text).strip()
    k = sp["kind"]
    if k == "bool":
        if t.lower() in ("true", "yes", "on", "1", "y"):
            return True
        if t.lower() in ("false", "no", "off", "0", "n"):
            return False
        raise ValueError(f"expected true or false, got '{t}'")
    if k in ("int", "float"):
        try:
            v = int(t) if k == "int" else float(t)
        except ValueError:
            raise ValueError(f"expected a {'whole number' if k == 'int' else 'number'}, got '{t}'")
        if v < sp["lo"] or v > sp["hi"]:
            raise ValueError(f"{v} is out of range ({range_text(sp)})")
        return v
    for c in sp["choices"]:
        if c.lower() == t.lower():
            return c
    raise ValueError(f"'{t}' is not allowed ({range_text(sp)})")


def check_key(key: str) -> dict:
    if key not in SPEC_INDEX:
        import difflib
        near = difflib.get_close_matches(key, SPEC_INDEX.keys(), n=3)
        hint = f" Did you mean: {', '.join(near)}?" if near else " Run 'python run.py config show' to list keys."
        raise ValueError(f"unknown setting '{key}'.{hint}")
    return SPEC_INDEX[key][2]


def get_setting(cfg: dict, key: str):
    _, mk, sp = SPEC_INDEX[key]
    return cfg.get("models", {}).get(mk, {}).get(sp["name"], sp["default"])


def set_setting(cfg: dict, key: str, value):
    _, mk, sp = SPEC_INDEX[key]
    cfg.setdefault("models", {}).setdefault(mk, {})[sp["name"]] = value


def parse_assignments(tokens: list) -> list:
    """Accept 'key=value' or 'key value' pairs. Returns [(key, parsed_value)]."""
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        if "=" in tok:
            key, raw = tok.split("=", 1)
            i += 1
        else:
            if i + 1 >= len(tokens):
                raise ValueError(f"no value given for '{tok}'")
            key, raw = tok, tokens[i + 1]
            i += 2
        out.append((key, parse_value(check_key(key), raw)))
    return out


def apply_overrides(cfg: dict, overrides: dict):
    for mk, opts in overrides.items():
        cfg.setdefault("models", {}).setdefault(mk, {}).update(opts)


def show_settings(cfg: dict, changed_only: bool = False):
    shown = 0
    for label, mk, specs in SETTING_GROUPS:
        lines = []
        for sp in specs:
            key = f"{mk}.{sp['name']}"
            val = get_setting(cfg, key)
            changed = val != sp["default"]
            if changed_only and not changed:
                continue
            mark = "*" if changed else " "
            lines.append(f" {mark} {key:<34} {str(val):<10} {sp['desc']}")
            lines.append(f"   {'':<34} default {sp['default']}; {range_text(sp)}")
        if lines:
            print(f"\n{label}")
            print("\n".join(lines))
            shown += 1
    if changed_only and not shown:
        print("All tunable settings are at their defaults.")
    else:
        print("\n(* = differs from default)")


def print_tuning(cfg: dict):
    diffs = [(k, get_setting(cfg, k), SPEC_INDEX[k][2]["default"])
             for k in SPEC_INDEX if get_setting(cfg, k) != SPEC_INDEX[k][2]["default"]]
    if not diffs:
        print("Settings:     all defaults")
        return
    print("Settings differing from defaults:")
    for k, v, d in diffs:
        print(f"  {k} = {v}   (default {d})")


def config_menu():
    cfg = load_config()
    backed_up = False
    while True:
        print("\n" + "=" * 70)
        print("  SETTINGS MENU  (changes are saved to config.json immediately)")
        print("=" * 70)
        for i, (label, _, _) in enumerate(SETTING_GROUPS, 1):
            print(f"  [{i}] {label}")
        sel = ask("\nStage number (Enter to finish): ").strip()
        if not sel:
            return
        if not sel.isdigit() or not (1 <= int(sel) <= len(SETTING_GROUPS)):
            print("Please enter a number from the list.")
            continue
        label, mk, specs = SETTING_GROUPS[int(sel) - 1]
        while True:
            print(f"\n{label}")
            for i, sp in enumerate(specs, 1):
                key = f"{mk}.{sp['name']}"
                val = get_setting(cfg, key)
                mark = "*" if val != sp["default"] else " "
                print(f"  [{i}]{mark} {sp['name']:<26} = {str(val):<10} {sp['desc']}")
            pick = ask("\nSetting number (Enter = back): ").strip()
            if not pick:
                break
            if not pick.isdigit() or not (1 <= int(pick) <= len(specs)):
                print("Please enter a number from the list.")
                continue
            sp = specs[int(pick) - 1]
            key = f"{mk}.{sp['name']}"
            print(f"  {sp['name']}: {sp['desc']}")
            print(f"  Allowed: {range_text(sp)}.  Default: {sp['default']}.  Current: {get_setting(cfg, key)}")
            raw = ask("  New value (Enter = cancel, 'd' = restore default): ").strip()
            if not raw:
                continue
            try:
                value = sp["default"] if raw.lower() == "d" else parse_value(sp, raw)
            except ValueError as e:
                print(f"  Not saved: {e}")
                continue
            if not backed_up:
                backup_config()
                backed_up = True
            set_setting(cfg, key, value)
            write_json(CONFIG_PATH, cfg)
            print(f"  Saved: {key} = {value}")


def safe_name(name: str) -> str:
    import re
    clean = re.sub(r"[^A-Za-z0-9_-]", "", name)
    if not clean:
        raise ValueError("preset names may use letters, numbers, '-' and '_'")
    return clean


def saved_presets() -> list:
    return sorted(p.stem for p in PRESET_DIR.glob("*.json")) if PRESET_DIR.exists() else []


def load_saved_preset(name: str) -> dict:
    path = PRESET_DIR / f"{safe_name(name)}.json"
    if not path.exists():
        raise ValueError(f"no saved preset named '{name}'. Saved: {', '.join(saved_presets()) or '(none)'}")
    data = json.loads(path.read_text(encoding="utf-8"))
    models = data.get("models", {})
    for mk, opts in models.items():
        for k, v in opts.items():
            sp = check_key(f"{mk}.{k}")
            models[mk][k] = parse_value(sp, v)
    return models


def apply_profile(cfg: dict, choice: str) -> dict:
    """Return a modified COPY of cfg for this run. Nothing is written to disk."""
    new_cfg = copy.deepcopy(cfg)
    if choice in PROFILES:
        print(f"\n--> Applying preset (this run only): {PROFILES[choice]['name']}")
        apply_overrides(new_cfg, PROFILES[choice]["config_overrides"])
    elif choice == "keep":
        print("\n--> Using config.json settings as-is.")
    else:
        print(f"\n--> Applying saved preset '{choice}' (this run only).")
        apply_overrides(new_cfg, load_saved_preset(choice))
    return new_cfg


# ---------------------------------------------------------------- vault handling

def normalize_user_path(text: str) -> Path:
    t = text.strip().strip('"').strip("'")
    return Path(os.path.expandvars(os.path.expanduser(t)))


def inspect_vault(path: Path) -> dict:
    """Read-only check of a candidate vault folder. Never creates anything."""
    p = Path(os.path.abspath(path if path.is_absolute() else BASE_DIR / path))
    info = {"path": p, "exists": p.exists(), "problem": None, "will_create": False,
            "levels": 0, "notes": 0, "vault_root": None}
    if p == BASE_DIR or BASE_DIR in p.parents:
        info["problem"] = (f"'{p}' is inside the pipeline project folder ({BASE_DIR}). "
                           "Choose your Obsidian vault folder instead.")
        return info

    def find_root(start: Path):
        for a in [start, *start.parents]:
            if (a / ".obsidian").is_dir():
                return a
        return None

    if info["exists"]:
        if not p.is_dir():
            info["problem"] = f"'{p}' exists but is a file, not a folder."
            return info
        try:
            with tempfile.NamedTemporaryFile(dir=p):
                pass
        except OSError as e:
            info["problem"] = f"cannot write to '{p}' ({e.strerror or e})."
            return info
        info["notes"] = len(list(p.glob("*.md")))
        info["vault_root"] = find_root(p)
        return info

    ancestor = next((a for a in p.parents if a.exists()), None)
    if ancestor is None:
        info["problem"] = f"the drive or root for '{p}' does not exist."
    elif not ancestor.is_dir():
        info["problem"] = f"'{ancestor}' is a file, so '{p}' cannot be created."
    elif not os.access(ancestor, os.W_OK):
        info["problem"] = f"cannot create folders under '{ancestor}' (not writable)."
    else:
        info["will_create"] = True
        info["levels"] = len(p.relative_to(ancestor).parts)
        info["vault_root"] = find_root(ancestor)
    return info


def describe_vault(info: dict):
    print(f"  Folder:   {info['path']}")
    if info["problem"]:
        print(f"  Problem:  {info['problem']}")
        return
    if info["will_create"]:
        print(f"  Status:   does not exist yet; it will be created when notes are published "
              f"({info['levels']} new folder level(s)).")
    else:
        print(f"  Status:   exists; existing folder will be UPDATED ({info['notes']} note(s) at top level).")
    if info["vault_root"]:
        print(f"  Vault:    inside Obsidian vault '{info['vault_root']}'")
    else:
        print("  Vault:    no .obsidian folder here or above. Notes will still be written, but "
              "Obsidian only indexes them if this folder is (or is inside) an opened vault.")


def choose_vault(args, base_cfg: dict):
    """The final vault folder is chosen by the user for every run (no built-in default).
    Returns (vault_path or None, save_as_last_used_flag)."""
    last = (base_cfg.get("paths", {}).get("last_vault_dir") or "").strip()

    if args.vault:
        info = inspect_vault(normalize_user_path(args.vault))
        print("\nFinal vault folder (from --vault):")
        describe_vault(info)
        return (None, False) if info["problem"] else (info["path"], True)

    if is_interactive() and not args.yes:
        while True:
            print("\n" + "-" * 70)
            if last:
                raw = ask(f"Final Obsidian vault folder for the .md notes\n  [Enter = last used: {last}]: ").strip()
            else:
                raw = ask("Final Obsidian vault folder for the .md notes (required)\n  Path: ").strip()
            if not raw and not last:
                print("  A vault folder is required for every run.")
                continue
            info = inspect_vault(normalize_user_path(raw) if raw else Path(last))
            describe_vault(info)
            if info["problem"]:
                print("  Please enter a different folder.")
                continue
            if info["will_create"]:
                if ask("  Create it when notes are published? [Y/n]: ").strip().lower().startswith("n"):
                    continue
            return info["path"], True

    print("\nA final vault folder is required for each run. Pass --vault \"PATH\", "
          "or run without -y to be asked.")
    return None, False


def file_digest(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def next_free(dest: Path) -> Path:
    n = 2
    while True:
        cand = dest.with_name(f"{dest.stem} ({n}){dest.suffix}")
        if not cand.exists():
            return cand
        n += 1


def _write_atomic(src: Path, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dest)


def publish_staging(staging: Path, vault: Path, policy: str, stamp: str) -> dict:
    result = {"vault": str(vault), "new": 0, "updated": 0, "unchanged": 0, "skipped": 0,
              "renamed": 0, "failed": [], "cancelled": False, "backup_dir": None}
    files = sorted(p for p in staging.rglob("*") if p.is_file()) if staging.exists() else []
    if not files:
        print("\nNo new notes or images were produced; nothing to publish.")
        shutil.rmtree(staging, ignore_errors=True)
        return result

    plan = []
    for f in files:
        rel = f.relative_to(staging)
        dest = vault / rel
        if not dest.exists():
            state = "new"
        elif dest.is_dir():
            state = "blocked"
        elif file_digest(f) == file_digest(dest):
            state = "identical"
        else:
            state = "changed"
        plan.append((f, rel, dest, state))

    count = lambda st: sum(1 for x in plan if x[3] == st)
    print("\n" + "=" * 70)
    print(f" PUBLISHING TO VAULT: {vault}")
    print("=" * 70)
    print(f"  New: {count('new')}   Changed: {count('changed')}   Identical (left alone): {count('identical')}")

    changed_notes = [x for x in plan if x[3] == "changed" and x[0].suffix.lower() == ".md"]
    if changed_notes:
        print("  Notes that already exist with different content:")
        for _, rel, _, _ in changed_notes:
            print(f"    - {rel}")
        if policy == "ask":
            if is_interactive():
                ans = ask("  [o] overwrite (old copies backed up)  [s] skip these  "
                          "[r] keep both (new copy gets ' (2)')  [c] cancel   (Enter = o): ").strip().lower()
                policy = {"s": "skip", "r": "rename", "c": "cancel"}.get(ans[:1], "overwrite")
            else:
                policy = "overwrite"
        if policy == "cancel":
            result["cancelled"] = True
            print(f"  Cancelled. Nothing was changed in the vault. Staged files kept in: {staging}")
            return result

    vault.mkdir(parents=True, exist_ok=True)
    backup_dir = BASE_DIR / "_backups" / "vault" / stamp

    for f, rel, dest, state in plan:
        try:
            if state == "identical":
                result["unchanged"] += 1
            elif state == "blocked":
                result["failed"].append(f"{rel}: a folder with this name exists in the vault")
            elif state == "new":
                _write_atomic(f, dest)
                result["new"] += 1
            else:
                is_note = f.suffix.lower() == ".md"
                if is_note and policy == "skip":
                    result["skipped"] += 1
                elif is_note and policy == "rename":
                    _write_atomic(f, next_free(dest))
                    result["renamed"] += 1
                else:
                    bpath = backup_dir / rel
                    bpath.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dest, bpath)
                    result["backup_dir"] = str(backup_dir)
                    _write_atomic(f, dest)
                    result["updated"] += 1
        except OSError as e:
            result["failed"].append(f"{rel}: {e}")

    print(f"  Published: {result['new']} new, {result['updated']} updated, {result['renamed']} kept-both, "
          f"{result['unchanged']} unchanged, {result['skipped']} skipped.")
    if result["backup_dir"]:
        print(f"  Replaced files were copied to: {result['backup_dir']}")
    if result["failed"]:
        print("  Some files could not be published (staged copies kept):")
        for item in result["failed"]:
            print(f"    - {item}")
        print(f"  Staging folder: {staging}")
    else:
        shutil.rmtree(staging, ignore_errors=True)
    return result


# ---------------------------------------------------------------- config command

def config_command(argv: list) -> int:
    parser = argparse.ArgumentParser(prog="run.py config", description="View and change settings")
    parser.add_argument("action", nargs="?", choices=["menu", "show", "set", "reset", "save", "load", "presets", "vault", "videos"])
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--changed", action="store_true", help="With 'show': list only settings that differ from defaults")
    args = parser.parse_args(argv)

    recover_config()
    action = args.action or ("menu" if is_interactive() else "show")

    try:
        if action == "menu":
            config_menu()
        elif action == "show":
            show_settings(load_config(), args.changed)
        elif action == "set":
            if not args.rest:
                raise ValueError("usage: config set key=value [key=value ...]")
            pairs = parse_assignments(args.rest)
            cfg = load_config()
            backup_config()
            for key, val in pairs:
                set_setting(cfg, key, val)
                print(f"Saved: {key} = {val}")
            write_json(CONFIG_PATH, cfg)
        elif action == "reset":
            if not args.rest:
                raise ValueError("usage: config reset <key | whisper | florence | qwen_vl | qwen_synthesis | all>")
            target = args.rest[0]
            keys = [k for k in SPEC_INDEX if target in ("all", k, SPEC_INDEX[k][1])]
            if not keys:
                check_key(target)
            cfg = load_config()
            backup_config()
            for k in keys:
                set_setting(cfg, k, SPEC_INDEX[k][2]["default"])
            write_json(CONFIG_PATH, cfg)
            print(f"Reset {len(keys)} setting(s) to defaults.")
        elif action == "save":
            if not args.rest:
                raise ValueError("usage: config save NAME")
            name = safe_name(args.rest[0])
            cfg = load_config()
            models = {}
            for k, (_, mk, sp) in SPEC_INDEX.items():
                models.setdefault(mk, {})[sp["name"]] = get_setting(cfg, k)
            PRESET_DIR.mkdir(parents=True, exist_ok=True)
            write_json(PRESET_DIR / f"{name}.json", {"models": models})
            print(f"Saved preset '{name}' -> {PRESET_DIR / (name + '.json')}")
        elif action == "load":
            if not args.rest:
                raise ValueError("usage: config load NAME")
            overrides = load_saved_preset(args.rest[0])
            cfg = load_config()
            backup_config()
            apply_overrides(cfg, overrides)
            write_json(CONFIG_PATH, cfg)
            print(f"Loaded preset '{args.rest[0]}' into config.json.")
        elif action == "vault":
            cfg = load_config()
            if args.rest:
                print("Checking folder (nothing is saved or created):")
                describe_vault(inspect_vault(normalize_user_path(" ".join(args.rest))))
            else:
                last = (cfg.get("paths", {}).get("last_vault_dir") or "").strip()
                if not last:
                    print("No vault folder has been used yet. You choose one at the start of each run "
                          "(or pass --vault).")
                else:
                    print("Last used vault folder (you are asked again each run):")
                    describe_vault(inspect_vault(Path(last)))
        elif action == "videos":
            cfg = load_config()
            if not args.rest:
                current = resolve_path(cfg.get("paths", {}).get("videos_dir", "videos"))
                print("Saved videos folder (read in place, never copied):")
                print(f"  Folder:   {current}")
                if not current.exists():
                    print("  Status:   does not exist")
                elif not current.is_dir():
                    print("  Status:   this is a file, not a folder")
                else:
                    top = len(find_videos(current) or [])
                    deep = len(find_videos(current, None, True) or [])
                    print(f"  Videos:   {top} at top level, {deep} including subfolders")
            else:
                target = normalize_user_path(" ".join(args.rest))
                target = Path(os.path.abspath(target if target.is_absolute() else BASE_DIR / target))
                if not target.exists() or not target.is_dir():
                    raise ValueError(f"'{target}' is not an existing folder. Nothing was changed.")
                backup_config()
                cfg.setdefault("paths", {})["videos_dir"] = str(target)
                write_json(CONFIG_PATH, cfg)
                top = len(find_videos(target) or [])
                deep = len(find_videos(target, None, True) or [])
                print(f"Saved videos folder: {target}  ({top} at top level, {deep} including subfolders)")
        elif action == "presets":
            print("Built-in (use with --profile): " + ", ".join(f"{k} = {v['name']}" for k, v in PROFILES.items()))
            names = saved_presets()
            print("Saved: " + (", ".join(names) if names else "(none yet; use 'config save NAME')"))
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    return 0


# ---------------------------------------------------------------- videos

def find_videos(videos_dir: Path, specific_file: str = None, recursive: bool = False):
    """Returns a list of videos, or None if the folder or file is invalid. Never creates folders."""
    if specific_file:
        target = Path(specific_file)
        if not target.is_absolute() and not target.exists():
            target = videos_dir / target
        if not target.exists() or not target.is_file():
            print(f"Error: Specific video file '{target}' does not exist.")
            return None
        return [target.resolve()]

    if not videos_dir.exists():
        print(f"Error: the videos folder does not exist: {videos_dir}")
        print("  Set it with --videos-dir \"PATH\" or: python run.py config videos \"PATH\"")
        return None
    if not videos_dir.is_dir():
        print(f"Error: the videos path is a file, not a folder: {videos_dir}")
        return None

    if recursive:
        found = []
        for root, dirs, files in os.walk(videos_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
            for name in sorted(files):
                if Path(name).suffix.lower() in VIDEO_EXTS:
                    found.append(Path(root) / name)
        return found

    return [p for p in sorted(videos_dir.glob("*")) if p.is_file() and p.suffix.lower() in VIDEO_EXTS]


def duplicate_stems(videos: list) -> dict:
    """Artifacts are keyed by file name, so two videos with the same name would overwrite each other."""
    seen = {}
    for v in videos:
        seen.setdefault(v.stem, []).append(v)
    return {k: v for k, v in seen.items() if len(v) > 1}


def pick_sample(videos: list, n: int) -> list:
    """Evenly spaced picks across the sorted list, for a more varied test set."""
    if n >= len(videos):
        return videos
    if n <= 1:
        return videos[:1]
    step = (len(videos) - 1) / (n - 1)
    return [videos[round(i * step)] for i in range(n)]


def inspect_video_aspect(video_path: Path) -> str:
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1, cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        aspect = "Vertical (9:16)" if h > w else "Horizontal (16:9)"
        return f"{int(w)}x{int(h)} | {aspect} | ~{int(dur)}s"
    except Exception:
        return "Unknown format"


def prompt_user_for_profile(videos: list) -> str:
    print("\n" + "=" * 70)
    print("  OBSIDIAN MULTIMODAL CATALOG PIPELINE - SETTINGS FOR THIS RUN")
    print("=" * 70)

    if len(videos) == 1:
        print(f"Target Video:  {videos[0].name} ({inspect_video_aspect(videos[0])})")
    else:
        print(f"Target Queue:  {len(videos)} videos")

    print("\nChoose settings for this run (presets are never saved to config.json):")
    print("  [Enter] Use current config.json settings as-is   <-- default")
    for k, v in PROFILES.items():
        print(f"  [{k}] {v['name']}")
        print(f"      -> {v['desc']}")
    print("  [5] Review / edit settings first")
    print("  (Tip: run with -y to skip every prompt.)")

    choice = ask("\nChoice: ").strip()
    if choice in PROFILES:
        return choice
    if choice == "5":
        return "edit"
    return "keep"


# ---------------------------------------------------------------- verification

def expected_output_path(stage: dict, vid: Path, artifacts_dir: Path, catalog_dir: Path) -> Path:
    stem = vid.stem
    suffix = stage["output_suffix"]
    if stage.get("expected_output_dir") == "vault_catalog":
        return catalog_dir / f"{stem}{suffix}"
    return artifacts_dir / stem / f"{stem}{suffix}"


def verify_output(path: Path, min_mtime: float = None):
    """Return (status, note). Statuses: ok, degraded, missing, empty, stale, invalid."""
    if not path.exists():
        return "missing", "expected file was not created"
    info = path.stat()
    if info.st_size == 0:
        return "empty", "file is empty"
    if min_mtime is not None and info.st_mtime < min_mtime:
        return "stale", "file was not updated by this run"
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            return "invalid", f"not valid JSON ({e})"
        if isinstance(data, dict) and "raw_output" in data:
            return "degraded", "model reply was not valid JSON (raw_output fallback); output may be truncated"
        if path.name.endswith(".final.json") and isinstance(data, dict):
            missing = [k for k in ("title", "summary") if not data.get(k)]
            if missing:
                return "degraded", "final JSON is missing: " + ", ".join(missing)
    return "ok", ""


# ---------------------------------------------------------------- execution

def run_stage_process(script_path: Path, videos: list):
    """Launch one worker. Returns its exit code, or None if it could not start."""
    if not script_path.exists():
        print(f"Error: Stage script does not exist: {script_path}")
        return None

    cmd = [sys.executable, str(script_path)]
    for v in videos:
        cmd.extend(["--video", str(v)])

    print("-" * 70)
    print(f"Launching Stage Worker: {script_path.name}  ({len(videos)} video(s))")
    print("-" * 70)
    try:
        return subprocess.run(cmd).returncode
    except KeyboardInterrupt:
        raise
    except Exception as e:
        print(f"Failed to execute {script_path.name}: {e}")
        return None


def execute(stages, videos, stages_dir, artifacts_dir, catalog_dir, force, dry_run, manifest):
    status = {v.stem: {} for v in videos}
    active = list(videos)

    for stage in stages:
        sid = stage["id"]
        label = f"Stage {sid} ({stage['name']})"
        script = stages_dir / stage["script"]
        pending = []

        for v in active:
            out = expected_output_path(stage, v, artifacts_dir, catalog_dir)
            if not force:
                st, note = verify_output(out)
                if st == "ok":
                    status[v.stem][sid] = {"status": "skipped", "note": "valid output already exists", "file": str(out)}
                    continue
            pending.append(v)

        record = {"id": sid, "name": stage["name"], "script": stage["script"],
                  "pending": [v.name for v in pending], "returncode": None, "seconds": 0.0}
        manifest["stages"].append(record)

        if not pending:
            print(f"[Skip] {label}: all outputs already valid.")
            continue

        if dry_run:
            print(f"[Dry run] {label}: would process {len(pending)} video(s).")
            for v in pending:
                status[v.stem][sid] = {"status": "dry-run", "note": "", "file": ""}
            continue

        started = time.time()
        rc = run_stage_process(script, pending)
        record["returncode"] = rc
        record["seconds"] = round(time.time() - started, 1)

        for v in pending:
            out = expected_output_path(stage, v, artifacts_dir, catalog_dir)
            if rc is None:
                st, note = "not-run", "worker could not be started"
            else:
                st, note = verify_output(out, min_mtime=started - 2)
                if st in FAIL_STATES and rc != 0:
                    note += f" (worker exit code {rc})"
            status[v.stem][sid] = {"status": st, "note": note, "file": str(out)}

        failed = {v.stem for v in pending if status[v.stem][sid]["status"] in FAIL_STATES}
        if failed:
            print(f"[Warn] {label}: {len(failed)} of {len(pending)} video(s) failed; "
                  f"they are skipped in later stages.")
        active = [v for v in active if v.stem not in failed]

    return status


def print_summary(stages, videos, status):
    labels = {"ok": "OK", "degraded": "WARN", "skipped": "SKIP", "dry-run": "DRY",
              "missing": "FAIL", "empty": "FAIL", "stale": "FAIL", "invalid": "FAIL",
              "not-run": "FAIL"}
    ids = [s["id"] for s in stages]
    print("\n" + "=" * 70)
    print(" RUN SUMMARY   (OK = verified, WARN = output degraded, SKIP = already valid, FAIL = no valid output)")
    print("=" * 70)
    header = f"{'video':<42}" + "".join(f"S{i:<5}" for i in ids)
    print(header)
    for v in videos:
        row = f"{v.stem[:40]:<42}"
        for i in ids:
            entry = status[v.stem].get(i)
            row += f"{(labels.get(entry['status'], '-') if entry else '-'):<6}"
        print(row)
    problems = []
    for v in videos:
        for i in ids:
            entry = status[v.stem].get(i)
            if entry and entry["status"] in FAIL_STATES | {"degraded"}:
                problems.append(f"  {v.stem} / stage {i}: {entry['status']} - {entry['note']}")
    if problems:
        print("\nProblems:")
        print("\n".join(problems))


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "config":
        return config_command(sys.argv[2:])

    parser = argparse.ArgumentParser(description="Multi-Modal Video Catalog Orchestrator (settings: 'run.py config')")
    parser.add_argument("--video", type=str, default=None, help="Process a single video by path or filename")
    parser.add_argument("--videos-dir", type=str, default=None, metavar="PATH", help="Folder that holds the videos, read in place (nothing is copied). Overrides config.json for this run")
    parser.add_argument("--recursive", action="store_true", help="Also scan subfolders of the videos folder")
    parser.add_argument("--stage", type=int, default=None, choices=[1, 2, 3, 4], help="Run only a specific stage ID (1-4)")
    parser.add_argument("--profile", type=str, default=None, help="Skip the prompt: 1, 2, 3, 'keep', or the name of a saved preset")
    parser.add_argument("-y", "--yes", action="store_true", help="Skip the settings prompt and use config.json as-is (a vault folder must then be given with --vault)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override one setting for this run only (repeatable), e.g. --set florence.sample_interval_sec=1.0")
    parser.add_argument("--vault", type=str, default=None, metavar="PATH", help="Final Obsidian folder for the .md notes. Required with -y; otherwise you are asked each run")
    parser.add_argument("--on-conflict", choices=["ask", "overwrite", "skip", "rename"], default="ask", help="What to do when a note already exists with different content (replaced files are always backed up)")
    parser.add_argument("--force", action="store_true", help="Recompute outputs even if valid ones exist")
    parser.add_argument("--sample", type=int, default=None, metavar="N", help="Test mode: process N evenly spaced videos into test_runs/<timestamp>/ (your real artifacts and vault are untouched)")
    parser.add_argument("--dry-run", action="store_true", help="Show which stages would run, without launching any worker")
    parser.add_argument("--update-models", action="store_true", help="Download newer revisions of the pipeline models found by the update check, then continue")
    parser.add_argument("--no-model-check", action="store_true", help="Skip the silent model update check for this run")
    args = parser.parse_args()

    recover_config()
    base_cfg = load_config()
    try:
        import model_check
        model_check.preflight(base_cfg, BASE_DIR, update=args.update_models, skip=args.no_model_check)
    except Exception:
        pass

    try:
        set_pairs = parse_assignments(args.set)
    except ValueError as e:
        print(f"Error in --set: {e}")
        return 1

    base_paths = base_cfg.get("paths", {})
    if args.videos_dir:
        videos_dir = normalize_user_path(args.videos_dir)
        videos_dir = videos_dir if videos_dir.is_absolute() else Path(os.path.abspath(videos_dir))
    else:
        videos_dir = resolve_path(base_paths.get("videos_dir", "videos"))
    videos = find_videos(videos_dir, args.video, args.recursive)
    if videos is None:
        return 1
    if not videos:
        print(f"No valid video files (.mp4, .mov, .mkv, .webm) found in {videos_dir}"
              f"{'' if args.recursive else ' (top level only; add --recursive to include subfolders)'}.")
        return 1
    dupes = duplicate_stems(videos)
    if dupes:
        print("Error: these videos share a file name, so their outputs would overwrite each other:")
        for stem, paths_ in dupes.items():
            for p_ in paths_:
                print(f"  {stem}: {p_}")
        print("Rename one of each pair, or point --videos-dir at a narrower folder.")
        return 1
    if args.sample and not args.video:
        videos = pick_sample(videos, args.sample)

    if args.profile:
        choice = args.profile
    elif args.yes or not is_interactive():
        choice = "keep"
    else:
        choice = prompt_user_for_profile(videos)
    if choice == "edit":
        config_menu()
        base_cfg = load_config()
        choice = "keep"

    try:
        cfg = apply_profile(base_cfg, choice)
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    for key, val in set_pairs:
        set_setting(cfg, key, val)
        print(f"--> Override for this run: {key} = {val}")

    vault = None
    if args.sample:
        print("\nTest mode: notes go to a scratch folder; your vault is not used.")
    else:
        vault, remember = choose_vault(args, base_cfg)
        if vault is None:
            print("No usable vault folder. Nothing was run.")
            return 1
        if remember and not args.dry_run:
            backup_config()
            base_cfg.setdefault("paths", {})["last_vault_dir"] = str(vault)
            write_json(CONFIG_PATH, base_cfg)
            cfg.setdefault("paths", {})["last_vault_dir"] = str(vault)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    paths = cfg["paths"]
    scratch = None
    staging = None
    if args.sample:
        scratch = BASE_DIR / "test_runs" / stamp
        paths["artifacts_dir"] = str(scratch / "artifacts")
        paths["vault_catalog_dir"] = str(scratch / "vault_catalog")
    elif not args.dry_run:
        staging = BASE_DIR / "_staging" / stamp
        paths["vault_catalog_dir"] = str(staging)

    artifacts_dir = resolve_path(paths.get("artifacts_dir", "artifacts"))
    catalog_dir = resolve_path(paths.get("vault_catalog_dir", "vault_catalog"))
    stages_dir = resolve_path(paths.get("stages_dir", "stages"))
    stages = cfg.get("stages", [])
    if args.stage:
        stages = [s for s in stages if s.get("id") == args.stage]

    if not args.dry_run:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        catalog_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Pipeline Orchestrator Active")
    print(f"Mode:         {'TEST (scratch)' if scratch else 'NORMAL'}{'  [DRY RUN]' if args.dry_run else ''}")
    print(f"Videos:       {len(videos)} from {videos_dir if not args.video else 'the file given'}"
          f"{' (including subfolders)' if args.recursive and not args.video else ''}  [read in place, not copied]")
    print(f"Artifacts:    {artifacts_dir}")
    if vault:
        print(f"Vault (final): {vault}")
        print(f"Staging:      {staging if staging else '(dry run: nothing written)'}")
    else:
        print(f"Notes output: {catalog_dir}  (test mode)")
    print_tuning(cfg)
    print("=" * 70)

    manifest = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "python": sys.executable,
        "platform": platform.platform(),
        "preset": choice,
        "set_overrides": args.set,
        "force": args.force,
        "dry_run": args.dry_run,
        "scratch_dir": str(scratch) if scratch else None,
        "vault": str(vault) if vault else None,
        "on_conflict": args.on_conflict,
        "videos_dir": str(videos_dir),
        "videos": [str(v) for v in videos],
        "effective_config": cfg,
        "stages": [],
    }

    status = {}
    publish_result = None
    interrupted = False
    try:
        with ConfigOverride(base_cfg, cfg):
            status = execute(stages, videos, stages_dir, artifacts_dir, catalog_dir,
                             args.force, args.dry_run, manifest)
        if staging is not None:
            publish_result = publish_staging(staging, vault, args.on_conflict, stamp)
            manifest["publish"] = publish_result
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. config.json has been restored.")
        if staging is not None and staging.exists():
            print(f"Unpublished notes remain in: {staging}")
    finally:
        manifest["finished"] = datetime.now().isoformat(timespec="seconds")
        manifest["interrupted"] = interrupted
        manifest["results"] = status
        if not args.dry_run:
            manifest_path = artifacts_dir / "_runs" / f"run_{stamp}.json"
            write_json(manifest_path, manifest)
            print(f"\nRun manifest: {manifest_path}")

    if interrupted:
        return 130

    print_summary(stages, videos, status)
    bad = (not args.dry_run) and any(
        entry["status"] in FAIL_STATES
        for per_video in status.values()
        for entry in per_video.values()
    )
    if publish_result and (publish_result["cancelled"] or publish_result["failed"]):
        bad = True
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
