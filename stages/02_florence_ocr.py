"""
Stage 2: Two-Pass Florence-2 Worker  (Florence worker v12.3)

Purpose: OCR is the spelling authority for proper nouns (people, places, organizations,
titles, years). Whisper writes names phonetically; the on-screen text is the only place
a name is written out letter by letter. Stage 4 turns names into [[wikilinks]], so one
wrong letter creates a wrong graph node. The structure below is built around that.

Pass 1 phases:
  A. Collect  - run Florence on sampled frames (static frames reused), keep ALL cleaned
                lines with their box, height and tilt. Saved as {stem}.florence_ocr_raw.json.
  B. Classify - per line: junk / UI chrome (whole-word match) / size gate. Proper-noun-like
                lines get a relaxed size gate. Pure Python, no model.
  C. Cluster  - group blurred variants of the same line in time. Variants seen in the SAME
                frame are different text and are never merged. The canonical spelling is the
                most complete well-supported variant, not the first one seen.
  D. Write    - output files, plus {stem}.florence_ocr_names.json (canonical spelling + every
                variant and its count) for Stage 4.
Phases B-D can be re-run without the model:  --from-raw
  E. Verify   - every non-URL line is checked for independent evidence: your known-names file,
                the Stage 1 transcript, a local word-frequency list (optional `wordfreq`), or
                several fresh identical reads. A line with none is marked [?]. It is NEVER
                altered or dropped; a screenshot, crop and timestamp are saved for review.
                Corrections you type in {stem}.florence_ocr_corrections.txt ("wrong => right")
                are applied on the next run.
  F. Captions - burned-in live captions (a repeated band of short-lived, speech-aligned lines) are
                moved to {stem}.florence_ocr_captions.txt and left out of the final OCR. Nothing is
                deleted. Stills, documents and screenshots take priority: Pass 2 cards are OCR'd at
                their own resolution and merged in. --keep-captions disables this.
  G. Merging  - Card OCR is merged into the matching frame line as an extra read (the most complete
                spelling wins). Stacked lines in one text block are joined into one phrase. Lines
                whose box touches the image edge, or that end in an odd short fragment on a single
                read, are marked [?] (probably clipped).
  H. Order    - Lines keep the model's reading order, card line cap is 100, Pass 2 runs every
                `pass2_interval_sec` (default 2.0 s), and frame sampling uses fewer beams
                (`frame_num_beams`, default 2) than card OCR (`card_num_beams`, default 3).
  I. Scene    - Scene text (shirts, logos, signs in live footage) is separated from overlays and
                documents and moved to {stem}.florence_ocr_scene_text.txt. A line is scene text only
                when evidence stacks up (tilted, moving, short ALLCAPS, recurring across the video, or
                listed in scene_text_words.txt). Numbered lists and sentences are protected.
                The explain file shows every signal so thresholds can be tuned. --keep-scene-text
                disables this.
  J. v10      - Captions are judged per APPEARANCE, not per merged cluster: a phrase that recurs
                (THERE'S NO, PUT IT ON YOUR) is many short appearances, not one long line. Lines in an
                established caption band that stay up to `caption_sticky_sec` (default 6) also count.
                The explain file says why every kept line was NOT treated as a caption.
  K. v11      - Motion gate: a sample is not OCR'd when the picture is in motion on BOTH sides (versus
                the previous and the next sample) and shows no stable high-contrast text structure.
                Moving POV/handheld shots are skipped; a title over moving footage is still read.
                A heartbeat read every `motion_heartbeat_sec` (default 3) keeps a safety net, skipped
                samples are marked "skipped": "motion" in the raw file, and Pass 2 skips them too.
                --no-motion-gate disables it.
  L. v12      - Merging: a shorter line joins a longer one only when it is a whole-word part of it and at
                least half its length, so a common word ("Google") no longer swallows unrelated lines.
                Small document text: lines below the height gate are admitted when they sit in an aligned
                block of `doc_text_min_lines`+ lines at least `doc_text_floor` tall (a screenshot or page),
                not when they are scattered. scene_tilt_deg default raised to 8.
  M. v12.1    - A watermark (a line present in most samples, e.g. "made with ...") is never joined with
                the lines next to it; dotted acronyms compare equal (R.I.P. = RIP).
  N. v12.2    - When the model reads a watermark fused into another line ("made with X Search Engine
                Land > SEO"), the watermark text is cut out and the rest is kept.
  O. v12.3    - Watermark lines may join each other (a two-line "made with / X" stays one line) but never
                a non-watermark line. A watermark is a line in >= `watermark_frac` (default 0.25) of the
                samples that stays in one place.
"""

import sys
import re
import json
import time
import argparse
from collections import Counter
from difflib import SequenceMatcher, get_close_matches
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"

DEFAULT_UI_CHROME_KEYWORDS = [
    "click on", "click here", "tap to", "tap here", "swipe", "drag",
    "select all", "select an", "select a ", "choose a ", "pick a ",
    "unlock", "sync", "syncing", "synced", "settings", "toggle",
    "enable", "disable", "menu", "sort by", "filter by",
    "viewing content", "aesthetic", "flipbook", "decide on",
    "add 10+", "add photos", "add photo", "hook + lyrics",
    "subscribe", "like and subscribe", "bell icon", "comment below", "leave in the comments",
]

NAME_CONNECTORS = {
    "of", "the", "de", "del", "da", "di", "van", "von", "der", "la", "le",
    "and", "&", "jr", "sr", "ii", "iii", "iv", "st",
}
YEAR_RE = re.compile(r"\b(?:1[5-9]|20)\d{2}\b")


def load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def format_timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 100)
    return f"{minutes:02d}:{secs:02d}.{millis:02d}"


# --------------------------------------------------------------------------
# Line classification (Phase B)
# --------------------------------------------------------------------------
def is_domain_or_url(text: str) -> bool:
    url_pattern = r'(https?://|www\.|[a-zA-Z0-9-]+\.(com|org|net|io|co|app|ai|tv|me|dev|sh|fm))'
    return bool(re.search(url_pattern, text.lower()))


def clean_ocr_text(raw_text: str) -> str:
    cleaned = re.sub(r'</?[a-zA-Z0-9_]+>', '', raw_text)
    cleaned = re.sub(r'[\*\#\~\|\_]{2,}', '', cleaned)
    return re.sub(r'\s+', ' ', cleaned).strip()


def is_noise_or_ticker(text: str) -> bool:
    lower = text.lower()
    if re.search(r'(-\d+[a-z]|\+\d+[a-z]|\.\d+[a-z])', lower):
        if "viewing content created" in lower or len(re.findall(r'-\d+[a-z]', lower)) >= 2:
            return True
    if len(text) < 3 and not is_domain_or_url(text):
        return True
    alpha_count = sum(c.isalnum() for c in text)
    if alpha_count / max(1, len(text)) < 0.45 and not is_domain_or_url(text):
        return True
    return False


def compile_ui_patterns(keywords: list) -> list:
    """Whole-word matching, so 'drag' no longer deletes 'Dragan Petrovic'."""
    patterns = []
    for kw in keywords:
        core = kw.strip().lower()
        if core:
            patterns.append((core, re.compile(r"(?<![a-z0-9])" + re.escape(core) + r"(?![a-z0-9])")))
    return patterns


def match_ui_keyword(text: str, patterns: list):
    lower = text.lower()
    for core, pat in patterns:
        if pat.search(lower):
            return core
    return None


def _words(text: str) -> list:
    return re.findall(r"[A-Za-z][A-Za-z'\u2019.\-]*", text)


def is_entity_like(text: str) -> bool:
    """Proper-noun-shaped: capitalized multi-word names/titles, single capitalized
    or ALLCAPS words (NEBRASKA), and years."""
    if YEAR_RE.search(text) and len(text) <= 40:
        return True
    words = _words(text)
    if not words or len(words) > 6:
        return False
    core = [w for w in words if w.lower().strip(".") not in NAME_CONNECTORS]
    if not core:
        return False
    if len(core) == 1:
        word = core[0].strip(".")
        return len(word) >= 4 and word[0].isupper()
    caps = [w for w in core if w[0].isupper()]
    return len(caps) >= 2 and len(caps) / len(core) >= 0.8


def classify_line(text, h_ratio, ui_patterns, min_h, name_min_h):
    """Return (kind, None) if the line is kept for clustering, else (None, reason)."""
    if is_noise_or_ticker(text):
        return None, "junk"
    if is_domain_or_url(text):
        return "url", None
    kw = match_ui_keyword(text, ui_patterns)
    if kw:
        return None, f"ui_chrome:{kw}"
    kind = "entity" if is_entity_like(text) else "text"
    threshold = name_min_h if kind == "entity" else min_h
    if h_ratio < threshold:
        return None, f"too_small:{h_ratio:.3f}<{threshold:.3f}"
    return kind, None


def box_height_ratio(box, img_height: int) -> float:
    if len(box) == 4:
        y1, y2 = box[1], box[3]
    elif len(box) == 8:
        ys = [box[1], box[3], box[5], box[7]]
        y1, y2 = min(ys), max(ys)
    else:
        return 1.0
    h = y2 - y1
    return (h / 1000.0) if (y2 <= 1000 and img_height > 1000) else (h / max(1, img_height))


END_PUNCT = (":", ".", "!", "?", ";")
SHORT_WORDS = set("""a i an am as at be by do go he if in is it me my no of on or so to up us we and are but can did
for get got had has her him his how its let may not now our out say see she the too two use was who why yes yet you
all any new one off old own put way day end few god hot job lot low men non per red run set sit sun top try war""".split())


def _stacked(a, b) -> bool:
    ax1, ay1, ax2, ay2 = a["box"]
    bx1, by1, bx2, by2 = b["box"]
    ha, hb = ay2 - ay1, by2 - by1
    if ha <= 0 or hb <= 0 or a["text"].rstrip().endswith(END_PUNCT):
        return False
    if bool(a.get("no_join")) != bool(b.get("no_join")):
        return False
    gap = by1 - ay2
    if gap > 0.9 * max(ha, hb) or gap < -0.5 * min(ha, hb):
        return False
    if not (0.6 <= ha / hb <= 1.6) or min(ax2, bx2) - max(ax1, bx1) <= 0:
        return False
    return abs((ax1 + ax2) / 2 - (bx1 + bx2) / 2) <= 0.25 or abs(ax1 - bx1) <= 0.05


def join_stacked_lines(lines, max_join=4):
    """Join vertically stacked lines of one text block into a single phrase. A line ending in
    : . ! ? ; closes its block. Lines without a box are passed through untouched."""
    lines = [dict(l, order=l.get("order", i)) for i, l in enumerate(lines)]
    boxed = sorted((l for l in lines if l.get("box")), key=lambda l: (l["box"][1], l["box"][0]))
    out = [l for l in lines if not l.get("box")]
    i = 0
    while i < len(boxed):
        group = [boxed[i]]
        while len(group) < max_join and i + len(group) < len(boxed) and _stacked(group[-1], boxed[i + len(group)]):
            group.append(boxed[i + len(group)])
        i += len(group)
        if len(group) == 1:
            out.append(group[0])
        else:
            boxes = [g["box"] for g in group]
            out.append({"text": " ".join(g["text"] for g in group), "h": max(g["h"] for g in group),
                        "order": min(g["order"] for g in group),
                        "tilt": max((g.get("tilt") or 0.0) for g in group),
                        "box": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                max(b[2] for b in boxes), max(b[3] for b in boxes)]})
    return out


def quad_tilt(box) -> float:
    """Degrees the text line is rotated from horizontal (0 for upright text)."""
    import math
    if len(box) != 8:
        return 0.0
    top = math.degrees(math.atan2(box[3] - box[1], box[2] - box[0]))
    bottom = math.degrees(math.atan2(box[5] - box[7], box[4] - box[6]))
    angle = abs((top + bottom) / 2.0) % 180
    return round(min(angle, 180 - angle), 1)


def normalize_box(box, img_w: int, img_h: int):
    """Return [x1, y1, x2, y2] as 0-1 fractions of the frame, or None."""
    try:
        if len(box) == 4:
            xs, ys = [box[0], box[2]], [box[1], box[3]]
        elif len(box) == 8:
            xs, ys = [box[i] for i in (0, 2, 4, 6)], [box[i] for i in (1, 3, 5, 7)]
        else:
            return None
        fx = lambda v: round(min(1.0, max(0.0, v / max(1, img_w))), 4)
        fy = lambda v: round(min(1.0, max(0.0, v / max(1, img_h))), 4)
        return [fx(min(xs)), fy(min(ys)), fx(max(xs)), fy(max(ys))]
    except Exception:
        return None


# --------------------------------------------------------------------------
# Clustering (Phase C)
# --------------------------------------------------------------------------
def normalize_key(text: str) -> str:
    lowered = re.sub(r"[^a-z0-9 ]+", " ", re.sub(r"(?<=\b\w)\.(?=\w\b)", "", text).casefold())
    return re.sub(r"\s+", " ", lowered).strip()


def keys_compatible(a: str, b: str, threshold: float) -> float:
    """Return a similarity score >= threshold if a and b look like variants of one line, else 0."""
    if a == b:
        return 1.0
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) >= 6 and len(shorter) >= 0.5 * len(longer) and f" {shorter} " in f" {longer} ":
        return 0.95
    ratio = SequenceMatcher(None, a, b).ratio()
    return ratio if ratio >= threshold else 0.0


def pick_canonical(variants: Counter) -> str:
    """Most complete variant that is reasonably well supported (>= half the top count)."""
    top = max(variants.values())
    pool = [v for v, n in variants.items() if n >= max(1, top / 2.0)]

    def rank(v):
        return (len(v.split()), variants[v], len(v))
    return max(pool, key=rank)


def cluster_observations(observations, window_sec, thr_text, thr_name):
    observations = sorted(observations, key=lambda o: (o["ts"], o["idx"], o["order"], o["key"]))
    seen_in_sample = set()
    clusters, active = [], []
    for obs in observations:
        dedupe = (obs["idx"], obs["key"])
        if dedupe in seen_in_sample:
            continue
        seen_in_sample.add(dedupe)

        active = [c for c in active if obs["ts"] - c["last_ts"] <= window_sec]
        best, best_score = None, 0.0
        for cluster in active:
            if obs["idx"] in cluster["samples"]:
                continue  # same frame, different text: distinct lines, never merged
            threshold = thr_name if (obs["kind"] == "entity" or cluster["kind"] == "entity") else thr_text
            score = max(keys_compatible(obs["key"], key, threshold) for key in cluster["variant_keys"])
            if score > best_score:
                best, best_score = cluster, score
        if best is None:
            best = {"samples": set(), "variants": Counter(), "variant_keys": set(),
                    "first_ts": obs["ts"], "last_ts": obs["ts"], "kind": obs["kind"], "max_h": 0.0,
                    "fresh": Counter(), "best": None, "geo": [],
                    "has_card": False, "has_frame": False, "card_file": None, "edge_texts": set(),
                    "order": obs["order"], "tilts": [], "times": []}
            clusters.append(best)
            active.append(best)
        best["samples"].add(obs["idx"])
        if obs.get("source") == "card":
            best["has_card"] = True
            best["card_file"] = best["card_file"] or obs.get("card_file")
            best["variants"][obs["text"]] += 2
        else:
            best["has_frame"] = True
            best["times"].append(obs["ts"])
            best["variants"][obs["text"]] += 1
        if obs.get("edge"):
            best["edge_texts"].add(obs["text"])
        if obs.get("tilt") is not None and obs.get("source") != "card":
            best["tilts"].append(obs["tilt"])
        best["variant_keys"].add(obs["key"])
        best["last_ts"] = max(best["last_ts"], obs["ts"])
        best["first_ts"] = min(best["first_ts"], obs["ts"])
        best["max_h"] = max(best["max_h"], obs["h"])
        if obs.get("box") and obs.get("source") != "card":
            bx = obs["box"]
            best["geo"].append(((bx[1] + bx[3]) / 2.0, obs["h"], (bx[0] + bx[2]) / 2.0))
        if obs["fresh"]:
            best["fresh"][obs["text"]] += 1
        if obs.get("source") != "card" and (best["best"] is None or obs["h"] > best["best"]["h"]):
            best["best"] = {"ts": obs["ts"], "box": obs.get("box"), "h": obs["h"]}
        if obs["kind"] == "entity" and best["kind"] == "text":
            best["kind"] = "entity"
    return merge_complementary_clusters(clusters, window_sec, thr_text, thr_name)


def merge_complementary_clusters(clusters, window_sec, thr_text, thr_name):
    """Second pass: join clusters that are the same line seen with and without extra words
    (e.g. 'Loran Schmidt' / 'Senator Loran Schmidt'). Clusters that ever shared a frame stay apart."""
    merged = True
    while merged:
        merged = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a, b = clusters[i], clusters[j]
                if a["samples"] & b["samples"]:
                    continue
                gap = max(a["first_ts"], b["first_ts"]) - min(a["last_ts"], b["last_ts"])
                if gap > window_sec:
                    continue
                thr = thr_name if "entity" in (a["kind"], b["kind"]) else thr_text
                key_a = normalize_key(pick_canonical(a["variants"]))
                key_b = normalize_key(pick_canonical(b["variants"]))
                if keys_compatible(key_a, key_b, thr) > 0:
                    a["samples"] |= b["samples"]
                    a["variants"].update(b["variants"])
                    a["variant_keys"] |= b["variant_keys"]
                    if (b["first_ts"], b["order"]) < (a["first_ts"], a["order"]):
                        a["order"] = b["order"]
                    a["first_ts"] = min(a["first_ts"], b["first_ts"])
                    a["last_ts"] = max(a["last_ts"], b["last_ts"])
                    a["max_h"] = max(a["max_h"], b["max_h"])
                    a["fresh"].update(b["fresh"])
                    a["geo"] += b["geo"]
                    a["tilts"] += b["tilts"]
                    a["times"] += b["times"]
                    a["has_card"] |= b["has_card"]
                    a["has_frame"] |= b["has_frame"]
                    a["card_file"] = a["card_file"] or b["card_file"]
                    a["edge_texts"] |= b["edge_texts"]
                    if b["best"] and (a["best"] is None or b["best"]["h"] > a["best"]["h"]):
                        a["best"] = b["best"]
                    if b["kind"] == "entity":
                        a["kind"] = "entity"
                    del clusters[j]
                    merged = True
                    break
            if merged:
                break
    return clusters


# --------------------------------------------------------------------------
# Verification (Phase E): flag, never alter
# --------------------------------------------------------------------------
HAVE_WORDFREQ = False
try:
    from wordfreq import zipf_frequency as _zipf
    HAVE_WORDFREQ = True
except Exception:
    _zipf = None

CONTRACTION_RE = re.compile(r"^(.+?)(n't|'ll|'re|'ve|'d|'m|'s)$")


def word_tokens(text: str, min_len: int) -> list:
    """Whole words. Apostrophes and hyphens stay inside the word (shouldn't, o'brien, mid-term)."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    out = []
    for raw in re.findall(r"[A-Za-z]+(?:['\-][A-Za-z]+)*", text):
        token = raw.casefold()
        if len(re.sub(r"[^a-z]", "", token)) >= min_len and token not in NAME_CONNECTORS:
            out.append(token)
    return out


def lookup_forms(token: str) -> list:
    """Forms to try, most specific first: the whole word, then its stem without a
    contraction or possessive ending (shouldn't -> should, senator's -> senator)."""
    forms = [token]
    match = CONTRACTION_RE.match(token)
    if match:
        forms.append(match.group(1))
    return forms


def expand_forms(tokens) -> set:
    expanded = set()
    for token in tokens:
        expanded.update(lookup_forms(token))
        if "-" in token:
            expanded.update(part for part in token.split("-") if len(part) >= 3)
    return expanded


def odd_letter_pattern(token: str) -> bool:
    token = re.sub(r"[^a-z]", "", token)
    if not token:
        return False
    vowels = sum(c in "aeiouy" for c in token)
    return (vowels / len(token) < 0.2 or vowels / len(token) > 0.75
            or re.search(r"[^aeiouy]{5,}", token) is not None or re.search(r"(.)\1\1", token) is not None)


def load_known_names(path: Path, vault_dir):
    phrases, tokens = set(), set()

    def add(line):
        key = normalize_key(line)
        if key:
            phrases.add(key)
            tokens.update(expand_forms(word_tokens(line, 3)))
    if path and path.is_file():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                add(line)
    if vault_dir and Path(vault_dir).is_dir():
        for index, note in enumerate(Path(vault_dir).rglob("*.md")):
            if index >= 20000:
                break
            if ".obsidian" not in note.parts:
                add(note.stem)
    return phrases, tokens


def load_transcript_tokens(path: Path) -> set:
    if not path.is_file():
        return set()
    text = re.sub(r"\[\d+:\d+(?:\.\d+)?\s*->\s*\d+:\d+(?:\.\d+)?\]", " ", path.read_text(encoding="utf-8", errors="ignore"))
    return expand_forms(word_tokens(text, 3))


def load_corrections(path: Path) -> dict:
    corrections = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=>" in line and not line.lstrip().startswith("#"):
                wrong, right = (part.strip() for part in line.split("=>", 1))
                if wrong and right:
                    corrections[normalize_key(wrong)] = right
    return corrections


class Verifier:
    def __init__(self, transcript_tokens, known_phrases, known_tokens, min_zipf, min_repeat, cutoff, short_zipf=4.5):
        self.transcript = set(transcript_tokens)
        self.known_phrases, self.known_tokens = set(known_phrases), set(known_tokens)
        self.min_zipf, self.min_repeat, self.cutoff = min_zipf, min_repeat, cutoff
        self.short_zipf = short_zipf
        self.pool = sorted(t for t in self.transcript if len(t) >= 4)

    def add_known(self, text):
        self.known_phrases.add(normalize_key(text))
        self.known_tokens.update(expand_forms(word_tokens(text, 3)))

    def _form_evidence(self, form):
        if form in self.known_tokens:
            return "known name"
        if form in self.transcript:
            return "spoken in transcript"
        if HAVE_WORDFREQ and _zipf(form, "en") >= self.min_zipf:
            return "common word"
        return None

    def token_evidence(self, token):
        for form in lookup_forms(token):
            found = self._form_evidence(form)
            if found:
                return found
        if "-" in token:
            parts = [p for p in token.split("-") if len(p) >= 2]
            found = [self._form_evidence(p) for p in parts]
            if parts and all(found):
                return found[0]
        return None

    def short_ending(self, cluster, fresh):
        """A single read ending in a rare 1-3 letter word is often a clipped longer word."""
        if not HAVE_WORDFREQ or self.short_zipf <= 0 or fresh >= 2:
            return None
        words = re.findall(r"[A-Za-z]+(?:['\u2019\-][A-Za-z]+)*", cluster["canonical"])
        if not words:
            return None
        last = words[-1].casefold()
        if len(last) > 3 or last in SHORT_WORDS or last in self.transcript or last in self.known_tokens:
            return None
        return last if _zipf(last, "en") < self.short_zipf else None

    def assess(self, cluster):
        """Return (verified, evidence list, unverified tokens, transcript suggestions)."""
        canonical = cluster["canonical"]
        if normalize_key(canonical) in self.known_phrases:
            return True, ["known name"], [], []
        fresh = cluster["fresh"].get(canonical, 0)
        if canonical in cluster.get("edge_texts", ()) and fresh < self.min_repeat:
            return False, [], ["clipped at edge"], []
        evidence, bad = set(), []
        for token in word_tokens(canonical, 4):
            found = self.token_evidence(token)
            if found:
                evidence.add(found)
            else:
                bad.append(token)
        if not bad:
            ending = self.short_ending(cluster, fresh)
            if ending:
                return False, [], [f"ends in short fragment '{ending}'"], []
            return True, sorted(evidence) or ["no word to check"], [], []
        if fresh >= self.min_repeat:
            return True, [f"{fresh} identical fresh reads"], [], []
        suggestions = []
        for token in bad:
            match = get_close_matches(token, self.pool, n=1, cutoff=self.cutoff)
            if match:
                suggestions.append(f"{token} -> {match[0]} (transcript)")
        return False, [], bad, suggestions


def apply_verification(kept, verifier, corrections):
    for cluster in kept:
        cluster.update(verified=True, evidence=["not checked"], bad_tokens=[], suggestions=[])
    if verifier is None:
        return
    for cluster in kept:
        for variant in list(cluster["variants"]):
            right = corrections.get(normalize_key(variant))
            if right:
                cluster["canonical"] = right
                cluster["variants"][right] += 0
                cluster["evidence"] = ["corrected by you"]
                verifier.add_known(right)
                cluster["corrected"] = True
                break
    for cluster in kept:
        if cluster.get("corrected") or cluster["kind"] == "url":
            if cluster["kind"] == "url":
                cluster["evidence"] = ["url"]
            continue
        verified, evidence, bad, suggestions = verifier.assess(cluster)
        cluster.update(verified=verified, evidence=evidence, bad_tokens=bad, suggestions=suggestions)
        if not verified and not cluster.get("has_frame") and cluster.get("card_file"):
            cluster["shots"] = {"full": cluster["card_file"]}


def marked(cluster) -> str:
    return (("[card] " if cluster.get("has_card") and not cluster.get("has_frame") else "")
            + ("[?] " if not cluster.get("verified", True) else "") + cluster["canonical"])


def capture_review_shots(video_path, flagged, attach_dir, stem, max_n):
    cap = cv2.VideoCapture(str(video_path))
    saved = 0
    for number, cluster in enumerate(flagged, start=1):
        if number > max_n:
            break
        best = cluster.get("best")
        if not best:
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, best["ts"] * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        height, width = frame.shape[:2]
        tag = f"{stem}_review{number:02d}_{format_timestamp(best['ts']).replace(':', '_')}"
        full, crop = frame.copy(), None
        box = best.get("box")
        if box:
            x1, y1, x2, y2 = int(box[0] * width), int(box[1] * height), int(box[2] * width), int(box[3] * height)
            cv2.rectangle(full, (x1, y1), (x2, y2), (0, 0, 255), max(2, width // 400))
            padx, pady = int((x2 - x1) * 0.25) + 8, int((y2 - y1) * 0.5) + 8
            crop = frame[max(0, y1 - pady):min(height, y2 + pady), max(0, x1 - padx):min(width, x2 + padx)]
            if crop.size and crop.shape[1] < 700:
                crop = cv2.resize(crop, None, fx=min(4.0, 700 / crop.shape[1]), fy=min(4.0, 700 / crop.shape[1]),
                                  interpolation=cv2.INTER_CUBIC)
        images = {}
        for label, image in (("full", full), ("crop", crop)):
            if image is not None and image.size:
                name = f"{tag}_{label}.png"
                Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(attach_dir / name, format="PNG")
                images[label] = name
        cluster["shots"] = images
        saved += 1
    cap.release()
    return saved


def render_review(stem, flagged):
    lines = [f"Florence OCR review: {stem}",
             "Lines marked [?] had no independent evidence (known names, transcript, word list, repeated fresh reads).",
             "Nothing was changed or removed. To fix one, add a line to the corrections file:  wrong => right", ""]
    for number, c in enumerate(flagged, start=1):
        variants = ", ".join(f"{v!r} x{n}" for v, n in c["variants"].most_common())
        lines.append(f"[?] {format_timestamp(c['first_ts'])} | {c['canonical']}")
        lines.append(f"    variants: {variants}")
        lines.append(f"    unverified words: {', '.join(c['bad_tokens'])}" + (
            "  (odd letter pattern)" if any(odd_letter_pattern(t) for t in c["bad_tokens"]) else ""))
        if c["suggestions"]:
            lines.append(f"    maybe: {'; '.join(c['suggestions'])}")
        if c.get("shots"):
            lines.append(f"    images: {', '.join(c['shots'].values())}")
        lines.append(f"    template: {c['canonical']} => ")
        lines.append("")
    return "\n".join(lines)


def review_payload(flagged):
    return [{"text": c["canonical"], "first_ts": format_timestamp(c["first_ts"]),
             "variants": dict(c["variants"].most_common()), "unverified_words": c["bad_tokens"],
             "suggestions": c["suggestions"], "images": c.get("shots", {})} for c in flagged]


# --------------------------------------------------------------------------
# Captions vs. documents (Phase F) and card OCR
# --------------------------------------------------------------------------
def _median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def load_transcript_segments(path: Path) -> list:
    segments = []
    if not path.is_file():
        return segments
    pattern = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\s*->\s*(\d+):(\d+(?:\.\d+)?)\]\s*(.*)")
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = pattern.match(line)
        if match:
            start = int(match.group(1)) * 60 + float(match.group(2))
            end = int(match.group(3)) * 60 + float(match.group(4))
            segments.append((start, end, match.group(5)))
    return segments


def contiguous_runs(times, max_gap, sample_ts=(), skipped_ts=frozenset()):
    """Group sample times into unbroken appearances: [[start, end], ...]. Samples skipped by the motion
    gate do not break an appearance."""
    runs = []
    for t in sorted(set(times)):
        if runs and (t - runs[-1][1] <= max_gap or (skipped_ts and all(
                x in skipped_ts for x in sample_ts if runs[-1][1] < x < t))):
            runs[-1][1] = t
        else:
            runs.append([t, t])
    return runs


def split_captions(kept, params, segments):
    """Return (captions, remaining). Each line is judged by its LONGEST SINGLE APPEARANCE, so a phrase
    that recurs through the video counts as many short appearances. A line is a caption if it is
    short-lived AND either sits in a repeated band of the frame, or (with a transcript) is time-aligned
    with speech. Once a band is established, lines in it that stay up to caption_sticky_sec also count.
    Every line left behind records why in c['caption_why_not'] (shown in the explain file)."""
    interval = params["sample_interval"]
    limit, sticky = params["caption_max_sec"], params.get("caption_sticky_sec", 0.0)
    for c in kept:
        c["runs"] = contiguous_runs(c.get("times", []), 1.6 * interval,
                                    params.get("_sample_ts", ()), params.get("_skipped_ts", frozenset()))
        c["duration"] = (max(e - s for s, e in c["runs"]) + interval) if c["runs"] else (c["last_ts"] - c["first_ts"] + interval)
    judged = [c for c in kept if c["kind"] != "url" and not c.get("has_card")]
    for c in judged:
        if c["geo"]:
            c["ycenter"] = _median([g[0] for g in c["geo"]])
            c["hmed"] = _median([g[1] for g in c["geo"]])
    short = [c for c in judged if c["duration"] <= limit]
    caption_ids = {}

    positioned = [c for c in short if c["geo"]]
    width = params["caption_band_width"]
    bands = []
    for band in sorted({int(c["ycenter"] / width) for c in positioned}):
        group = [c for c in positioned if abs(int(c["ycenter"] / width) - band) <= 1]
        if len(group) < params["caption_min_lines"] or len(group) < 0.35 * len(short):
            continue
        heights = [c["hmed"] for c in group]
        mean_h = sum(heights) / len(heights)
        spread = (sum((h - mean_h) ** 2 for h in heights) / len(heights)) ** 0.5
        if mean_h > 0 and spread / mean_h <= 0.45:
            for c in group:
                caption_ids[id(c)] = "caption band"
            bands.append((band, mean_h))

    if bands and sticky > limit:
        for c in judged:
            if id(c) in caption_ids or not c["geo"] or c["duration"] > sticky:
                continue
            if LIST_START.match(c["canonical"]) or len(c["canonical"].split()) > 5:
                continue
            for band, mean_h in bands:
                if abs(int(c["ycenter"] / width) - band) <= 1 and 0.65 <= c["hmed"] / mean_h <= 1.35:
                    caption_ids[id(c)] = "caption band (slow)"
                    break

    if segments:
        aligned = []
        for c in short:
            if id(c) in caption_ids:
                continue
            tokens = word_tokens(c["canonical"], 3)
            if len(tokens) < 2:
                continue
            spoken = " ".join(text for start, end, text in segments
                              if any(end >= rs - 1.5 and start <= re_ + 2.5 for rs, re_ in c["runs"]))
            spoken_forms = expand_forms(word_tokens(spoken, 3))
            hit = sum(1 for t in tokens if set(lookup_forms(t)) & spoken_forms) / len(tokens)
            if hit >= params["caption_time_align"]:
                aligned.append(c)
        if len(aligned) + len(caption_ids) >= params["caption_min_lines"]:
            for c in aligned:
                caption_ids[id(c)] = "time-aligned with speech"

    centers = ", ".join(f"{b * width + width / 2:.2f}" for b, _ in bands) or "none"
    cap_limit = max(limit, sticky) if bands else limit
    captions, remaining = [], []
    for c in kept:
        if id(c) in caption_ids:
            c["caption_reason"] = caption_ids[id(c)]
            captions.append(c)
            continue
        y = c.get("ycenter")
        if c["kind"] == "url":
            why = "url"
        elif c.get("has_card"):
            why = "card line"
        elif y is None:
            why = "no position data"
        elif c["duration"] > cap_limit:
            why = f"longest appearance {c['duration']:.1f}s > {cap_limit:.1f}s"
        elif not bands:
            why = f"no caption band found (needs {params['caption_min_lines']} short lines at similar height); y={y:.2f}"
        else:
            why = f"not in a caption band (y={y:.2f}, h={c['hmed']:.3f}; bands at y={centers})"
        c["caption_why_not"] = why
        remaining.append(c)
    return captions, remaining


def ocr_cards(selection, saved_names, processor, model, device, torch_dtype, max_lines, beams=3):
    """OCR each extracted still card at its own resolution (sharper than a squashed full frame)."""
    import torch
    prompt = "<OCR_WITH_REGION>"
    cards = []
    for item, name in zip(selection, saved_names):
        image = item["pil_img"]
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch_dtype)
        with torch.no_grad():
            generated = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                       max_new_tokens=1024, num_beams=beams, do_sample=False)
        decoded = processor.batch_decode(generated, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(decoded, task=prompt, image_size=(image.width, image.height))
        result = parsed.get(prompt, {})
        lines = []
        for box, text in zip(result.get("quad_boxes", []), result.get("labels", [])):
            cleaned = clean_ocr_text(text)
            if cleaned:
                lines.append({"text": cleaned, "h": round(box_height_ratio(box, image.height), 4),
                              "box": normalize_box(box, image.width, image.height)})
        cards.append({"file": name, "ts": round(item["timestamp"], 2), "lines": lines[:max_lines]})
    return cards


# --------------------------------------------------------------------------
# Scene text (shirts, logos, signs) vs overlays/documents (Phase I)
# --------------------------------------------------------------------------
LIST_START = re.compile(r"^\s*\d+\s*[\.\):]")


def _std(values) -> float:
    if len(values) < 3:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def load_scene_words(path: Path):
    """scene_text_words.txt: one word or phrase per line (brands, team names, shirt slogans)."""
    phrases, singles = set(), set()
    if path and path.is_file():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                key = normalize_key(line)
                if key:
                    phrases.add(key)
                    if " " not in key:
                        singles.add(key)
    return phrases, singles


def _recurs(cluster, others, window, threshold) -> bool:
    key = normalize_key(cluster["canonical"])
    for other in others:
        if other is cluster:
            continue
        gap = max(other["first_ts"] - cluster["last_ts"], cluster["first_ts"] - other["last_ts"])
        if gap > window and keys_compatible(key, normalize_key(other["canonical"]), threshold) > 0:
            return True
    return False


def split_scene_text(kept, params, scene_phrases, scene_singles):
    """Move likely scene text (not overlays/documents) out of the kept lines. Only frame-only
    lines are judged; card lines are never moved. A line moves only when signals stack up:
    listed, or tilted+(moving or short ALLCAPS), or short ALLCAPS+(recurring or moving).
    Numbered lists and sentences are protected."""
    frames = [c for c in kept if c.get("has_frame") and not c.get("has_card") and c["kind"] != "url"]
    scene, ids = [], set()
    for c in frames:
        text = c["canonical"]
        words = re.findall(r"[A-Za-z0-9'\u2019\-]+", text)
        letters = [ch for ch in text if ch.isalpha()]
        protected = bool(LIST_START.match(text)) or len(words) >= 5 or (
            len(words) >= 4 and any(ch.islower() for ch in letters))
        short_caps = 1 <= len(words) <= 3 and len(letters) >= 3 and not any(ch.islower() for ch in letters)
        tilts = sorted(c["tilts"])
        tilt = tilts[len(tilts) // 2] if tilts else None
        tilted = tilt is not None and tilt >= params["scene_tilt_deg"]
        spread = max(_std([g[0] for g in c["geo"]]), _std([g[2] for g in c["geo"]]))
        moving = spread >= params["scene_move_std"]
        recurs = _recurs(c, frames, params["merge_window_sec"], params["similarity_threshold"])
        listed = normalize_key(text) in scene_phrases or any(t in scene_singles for t in word_tokens(text, 3))
        decision = (not protected) and (listed or (tilted and (moving or short_caps))
                                        or (short_caps and (recurs or moving)))
        c["scene_metrics"] = {"tilt": tilt, "move_std": round(spread, 3), "short_caps": short_caps,
                              "recurs": recurs, "listed": listed, "protected": protected, "moved": decision}
        if decision:
            ids.add(id(c))
    remaining = []
    for c in kept:
        (scene if id(c) in ids else remaining).append(c)
    return scene, remaining


# --------------------------------------------------------------------------
# Phases B + C (+ F, I, E): pure Python; used by Pass 1 and by --from-raw
# --------------------------------------------------------------------------
def doc_block_lines(lines, floor, min_lines):
    """ids of lines that belong to an aligned text block (shared left edge or centre) of at least
    min_lines lines, each at least `floor` tall: the shape of a document or screenshot."""
    cand = [l for l in lines if l.get("box") and l["h"] >= floor]
    if len(cand) < min_lines:
        return set()
    found = set()
    for key in (lambda l: round(l["box"][0] / 0.04), lambda l: round((l["box"][0] + l["box"][2]) / 2 / 0.06)):
        bins = {}
        for l in cand:
            bins.setdefault(key(l), []).append(l)
        for group in bins.values():
            if len(group) >= min_lines:
                found.update(id(l) for l in group)
    return found


def build_ocr_result(samples, params, verifier=None, corrections=None, segments=None, cards=None,
                     scene_words=None):
    ui_patterns = compile_ui_patterns(params["ui_chrome_keywords"])
    params = dict(params, _sample_ts=[s["ts"] for s in samples],
                  _skipped_ts=frozenset(s["ts"] for s in samples if s.get("skipped")))
    raw_drops = {}
    observations = []
    join = params.get("join_lines", True)
    counts, spots = Counter(), {}
    for s in samples:
        seen = set()
        for l in s["lines"]:
            key = normalize_key(l.get("text", ""))
            if not key or key in seen:
                continue
            seen.add(key)
            counts[key] += 1
            if l.get("box"):
                spots.setdefault(key, []).append(((l["box"][0] + l["box"][2]) / 2, (l["box"][1] + l["box"][3]) / 2))

    def steady(key):
        pts = spots.get(key)
        return not pts or (_std([p[0] for p in pts]) < 0.02 and _std([p[1] for p in pts]) < 0.02)

    watermark_keys = {k for k, n in counts.items()
                      if n >= 10 and n >= params.get("watermark_frac", 0.25) * len(samples) and steady(k)}

    def is_watermark(text):
        key = normalize_key(text)
        return bool(key) and any(keys_compatible(key, w, 0.8) for w in watermark_keys)

    wm_patterns = [re.compile(r"\W*".join(re.escape(w) for w in key.split()), re.I) for key in watermark_keys if len(key) >= 8]

    def strip_watermark(text):
        for pattern in wm_patterns:
            rest = pattern.sub(" ", text, count=1)
            if rest != text and len(normalize_key(rest)) >= 3:
                text = re.sub(r"\s+", " ", rest).strip(" -|:")
        return text

    def prepare(raw_lines):
        raw_lines = [dict(l, text=strip_watermark(l["text"])) for l in raw_lines] if wm_patterns else raw_lines
        raw_lines = [dict(l, no_join=is_watermark(l["text"])) for l in raw_lines] if watermark_keys else raw_lines
        return join_stacked_lines(raw_lines) if join else [dict(l, order=i) for i, l in enumerate(raw_lines)]

    admitted = 0
    for sample in samples:
        prepared = prepare(sample["lines"])
        block = doc_block_lines(prepared, params["doc_text_floor"], params["doc_text_min_lines"]) \
            if params.get("doc_text_floor", 0) > 0 else set()
        for line in prepared:
            in_block = id(line) in block
            kind, reason = classify_line(line["text"], line["h"], ui_patterns,
                                         params["doc_text_floor"] if in_block else params["min_height_ratio"],
                                         params["doc_text_floor"] if in_block else params["name_min_height_ratio"])
            if kind is not None and in_block and line["h"] < (
                    params["name_min_height_ratio"] if kind == "entity" else params["min_height_ratio"]):
                admitted += 1
            if kind is None:
                entry = raw_drops.setdefault((reason, line["text"]), [0, sample["ts"]])
                entry[0] += 1
                continue
            box = line.get("box")
            observations.append({"idx": sample["idx"], "ts": sample["ts"], "text": line["text"],
                                 "key": normalize_key(line["text"]), "kind": kind, "h": line["h"],
                                 "fresh": not sample.get("reused", False), "box": box, "source": "frame",
                                 "order": line.get("order", 0), "tilt": line.get("tilt"),
                                 "edge": bool(box and (box[0] <= 0.015 or box[2] >= 0.985))})
    for card_index, card in enumerate(cards or []):
        seen_keys = set()
        for line in prepare(card["lines"]):
            key = normalize_key(line["text"])
            if not key or key in seen_keys:
                continue
            kind, reason = classify_line(line["text"], 1.0, ui_patterns, 0.0, 0.0)
            if kind is None:
                entry = raw_drops.setdefault((reason, line["text"]), [0, card["ts"]])
                entry[0] += 1
                continue
            seen_keys.add(key)
            box = line.get("box")
            observations.append({"idx": -(card_index + 1), "ts": card["ts"], "text": line["text"], "key": key,
                                 "kind": kind, "h": 0.0, "fresh": True, "box": box, "source": "card",
                                 "card_file": card["file"], "order": line.get("order", 0),
                                 "edge": bool(box and (box[0] <= 0.015 or box[2] >= 0.985))})
    observations = [o for o in observations if o["key"]]

    clusters = cluster_observations(observations, params["merge_window_sec"],
                                    params["similarity_threshold"], params["name_similarity_threshold"])
    kept, dropped = [], []
    for cluster in clusters:
        support = len(cluster["samples"])
        canonical = pick_canonical(cluster["variants"])
        cluster["canonical"], cluster["support"] = canonical, support
        if cluster["kind"] == "url" or cluster["has_card"] or support >= params["min_persistence"]:
            kept.append(cluster)
        elif cluster["kind"] == "entity" and cluster["max_h"] >= params["min_height_ratio"]:
            cluster["note"] = "single sample, prominent name kept"
            kept.append(cluster)
        else:
            dropped.append(cluster)
    kept.sort(key=lambda c: (c["first_ts"], c.get("order", 0)))
    captions = []
    if params.get("caption_filter"):
        captions, kept = split_captions(kept, params, segments or [])
    scene = []
    if params.get("scene_filter"):
        scene, kept = split_scene_text(kept, params, *(scene_words or (set(), set())))
    kept.sort(key=lambda c: (c["first_ts"], c.get("order", 0)))
    apply_verification(kept, verifier, corrections or {})
    return {"kept": kept, "dropped": dropped, "raw_drops": raw_drops, "captions": captions, "scene": scene,
            "doc_admitted": admitted}


def render_explain(stem, result, params):
    lines = [f"Florence OCR explain: {stem}", "Parameters: " + json.dumps(
        {k: v for k, v in params.items() if k != "ui_chrome_keywords" and not k.startswith("_")}), ""]
    lines.append("== Dropped before clustering (reason | count | first seen | text) ==")
    for (reason, text), (count, ts) in sorted(result["raw_drops"].items(), key=lambda kv: kv[1][1]):
        lines.append(f"{reason} | x{count} | {format_timestamp(ts)} | {text}")
    lines += ["", "== Merged variants (canonical <- variants with counts) =="]
    for c in result["kept"]:
        if len(c["variants"]) > 1:
            variants = ", ".join(f"{v!r} x{n}" for v, n in c["variants"].most_common())
            lines.append(f"[{format_timestamp(c['first_ts'])}] {c['canonical']!r} <- {variants}")
    lines += ["", "== Moved to captions file (burned-in captions, not deleted) =="]
    for c in result.get("captions", []):
        lines.append(f"[{format_timestamp(c['first_ts'])}] {c['canonical']!r} | {c['caption_reason']} | longest appearance {c['duration']:.1f}s, {len(c['runs'])} appearance(s)")
    lines += ["", "== Moved to scene-text file (shirts/logos/signs, not deleted) =="]
    for c in result.get("scene", []):
        lines.append(f"[{format_timestamp(c['first_ts'])}] {c['canonical']!r} | {c['scene_metrics']}")
    lines += ["", "== Scene-text signals for kept frame lines (tune scene_* settings from this) =="]
    for c in result["kept"]:
        if c.get("scene_metrics"):
            lines.append(f"[{format_timestamp(c['first_ts'])}] {c['canonical']!r} | {c['scene_metrics']}")
    lines += ["", "== Dropped after clustering (too few samples) =="]
    for c in sorted(result["dropped"], key=lambda c: c["first_ts"]):
        lines.append(f"[{format_timestamp(c['first_ts'])}] {c['canonical']!r} support={c['support']} kind={c['kind']} max_h={c['max_h']:.3f}")
    lines += ["", "== Kept (timestamp | kind | support | text) =="]
    for c in result["kept"]:
        extra = f" ({c['note']})" if c.get("note") else ""
        status = "verified: " + ", ".join(c["evidence"]) if c.get("verified", True) else "UNVERIFIED [?]"
        check = f" | not a caption: {c['caption_why_not']}" if c.get("caption_why_not") else ""
        lines.append(f"[{format_timestamp(c['first_ts'])}] {c['kind']} | support={c['support']} | {marked(c)}{extra} | {status}{check}")
    return "\n".join(lines)


def names_payload(result):
    return [{
        "text": c["canonical"], "first_ts": format_timestamp(c["first_ts"]),
        "last_ts": format_timestamp(c["last_ts"]), "support": c["support"],
        "variants": dict(c["variants"].most_common()),
        "verified": c.get("verified", True), "evidence": c.get("evidence", []),
        "source": ("frame+card" if c.get("has_card") and c.get("has_frame") else "card" if c.get("has_card") else "frame"),
    } for c in result["kept"] if c["kind"] == "entity"]


# --------------------------------------------------------------------------
# Static-frame skipping + Phase A collection
# --------------------------------------------------------------------------
def frame_thumb(frame) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def is_static_frame(thumb, prev_thumb, ts, prev_run_ts, diff_thr, reuse_sec) -> bool:
    if prev_thumb is None or (ts - prev_run_ts) >= reuse_sec:
        return False
    return float(np.abs(thumb - prev_thumb).mean()) < diff_thr


def small_gray(frame, width: int = 320) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height = max(1, int(round(gray.shape[0] * width / gray.shape[1])))
    return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)


def in_motion(prev_gray, gray, next_gray, diff_thr: float, stable_frac: float) -> bool:
    """True when the picture changes a lot on BOTH sides of this sample AND almost no sharp edge stays
    put across all three samples. A title or caption over moving footage leaves stable edges, so it
    is not treated as motion; a hard cut changes on one side only, so it is not either."""
    if prev_gray is None or gray is None or next_gray is None:
        return False
    if prev_gray.shape != gray.shape or next_gray.shape != gray.shape:
        return False
    before, after = np.abs(gray - prev_gray), np.abs(next_gray - gray)
    if float(before.mean()) < diff_thr or float(after.mean()) < diff_thr:
        return False
    grad = np.zeros_like(gray)
    grad[:, :-1] = np.abs(np.diff(gray, axis=1))
    grad[:-1, :] = np.maximum(grad[:-1, :], np.abs(np.diff(gray, axis=0)))
    stable = (grad > 30.0) & (before < 6.0) & (after < 6.0)
    return float(stable.mean()) < stable_frac


def should_skip_motion(prev_gray, gray, next_gray, ts, last_run_ts, motion) -> bool:
    """Skip only for moving shots, and never for longer than the heartbeat interval."""
    if not motion or not motion.get("enabled"):
        return False
    if ts - last_run_ts >= motion["heartbeat_sec"]:
        return False
    return in_motion(prev_gray, gray, next_gray, motion["diff"], motion["stable_frac"])


def collect_raw_ocr(cap, video_fps, total_frames, step, frame_h, processor, model, device, torch_dtype,
                    static_thr, reuse_sec, stem, beams=2, motion=None):
    import torch
    started = time.time()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ocr_prompt = "<OCR_WITH_REGION>"
    samples = []
    st = {"runs": 0, "reused": 0, "moved": 0, "thumb": None, "run_ts": -1e9, "lines": [],
          "gray": None, "last_ts": -1e9}
    pbar = tqdm(total=max(1, total_frames // step), desc=f"  [Pass 1/2: OCR] [{stem[:12]}]", leave=False)

    def handle(item, next_gray):
        ts, thumb, frame = item["ts"], item["thumb"], item["frame"]
        if should_skip_motion(st["gray"], item["gray"], next_gray, ts, st["last_ts"], motion):
            st["moved"] += 1
            samples.append({"idx": len(samples), "ts": round(ts, 2), "reused": False, "lines": [],
                            "skipped": "motion"})
        else:
            st["last_ts"] = ts
            if is_static_frame(thumb, st["thumb"], ts, st["run_ts"], static_thr, reuse_sec):
                st["reused"] += 1
                lines, was_reused = st["lines"], True
            else:
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                inputs = processor(text=ocr_prompt, images=pil_img, return_tensors="pt").to(device, torch_dtype)
                with torch.no_grad():
                    gen_ids = model.generate(
                        input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                        max_new_tokens=1024, num_beams=beams, do_sample=False)
                decoded = processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
                parsed = processor.post_process_generation(decoded, task=ocr_prompt,
                                                           image_size=(pil_img.width, pil_img.height))
                result = parsed.get(ocr_prompt, {})
                lines = []
                for box, text in zip(result.get("quad_boxes", []), result.get("labels", [])):
                    cleaned = clean_ocr_text(text)
                    if cleaned:
                        lines.append({"text": cleaned, "h": round(box_height_ratio(box, pil_img.height), 4),
                                      "box": normalize_box(box, pil_img.width, pil_img.height),
                                      "tilt": quad_tilt(box)})
                st["runs"] += 1
                st["thumb"], st["run_ts"], st["lines"], was_reused = thumb, ts, lines, False
            samples.append({"idx": len(samples), "ts": round(ts, 2), "reused": was_reused, "lines": lines})
        st["gray"] = item["gray"]
        pbar.update(1)

    pending, frame_idx = None, 0
    while cap.grab():
        if frame_idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                item = {"ts": frame_idx / video_fps, "frame": frame, "thumb": frame_thumb(frame),
                        "gray": small_gray(frame) if motion and motion.get("enabled") else None}
                if pending is not None:
                    handle(pending, item["gray"])
                pending = item
        frame_idx += 1
    if pending is not None:
        handle(pending, None)
    pbar.close()
    stats = {"samples": len(samples), "model_runs": st["runs"], "reused": st["reused"],
             "motion_skipped": st["moved"], "time": time.time() - started}
    return samples, frame_idx, stats


# --------------------------------------------------------------------------
# Pass 2: diverse still-image extraction
# --------------------------------------------------------------------------
def has_prominent_white_text_bubble(crop_np: np.ndarray) -> bool:
    if crop_np.shape[0] < 40 or crop_np.shape[1] < 40:
        return False
    gray = cv2.cvtColor(crop_np, cv2.COLOR_RGB2GRAY)
    _, white_mask = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crop_total_area = float(crop_np.shape[0] * crop_np.shape[1])
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        box_ratio = float(w * h) / crop_total_area
        if 0.07 <= box_ratio <= 0.45:
            aspect = w / float(max(1, h))
            if 1.1 <= aspect <= 4.2:
                return True
    return False


def compute_perceptual_fingerprint(image: Image.Image):
    gray = image.convert('L')
    resized_d = gray.resize((9, 8), Image.Resampling.LANCZOS)
    diff = np.array(resized_d)[:, 1:] > np.array(resized_d)[:, :-1]
    dhash_val = sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])
    resized_a = np.array(gray.resize((8, 8), Image.Resampling.LANCZOS), dtype=np.float32)
    ahash_bits = (resized_a > resized_a.mean()).flatten()
    ahash_val = sum([2 ** i for (i, v) in enumerate(ahash_bits) if v])
    rgb_thumb = image.convert('RGB').resize((32, 32), Image.Resampling.BILINEAR)
    mean_rgb = np.array(rgb_thumb, dtype=np.float32).mean(axis=(0, 1))
    gray_32 = np.array(gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    return {"dhash": dhash_val, "ahash": ahash_val, "rgb": mean_rgb, "gray_thumb": gray_32}


def is_strict_still_media_card(box, img_w: int, img_h: int, crop_np: np.ndarray) -> bool:
    x1, y1, x2, y2 = box
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    if not (0.12 <= (w * h) / float(img_w * img_h) <= 0.85):
        return False
    if not (0.55 <= w / float(h) <= 1.85):
        return False
    if has_prominent_white_text_bubble(crop_np):
        return False
    if crop_np.shape[0] > 20 and crop_np.shape[1] > 20:
        gray = cv2.cvtColor(crop_np, cv2.COLOR_RGB2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < 80.0:
            return False
    return True


def compute_visual_distance(fp1: dict, fp2: dict) -> float:
    d_dist = bin(fp1["dhash"] ^ fp2["dhash"]).count('1') / 64.0
    a_dist = bin(fp1["ahash"] ^ fp2["ahash"]).count('1') / 64.0
    hash_dist = (d_dist + a_dist) / 2.0
    rgb_dist = np.linalg.norm(fp1["rgb"] - fp2["rgb"]) / 441.67
    img1 = fp1["gray_thumb"] - fp1["gray_thumb"].mean()
    img2 = fp2["gray_thumb"] - fp2["gray_thumb"].mean()
    n1, n2 = np.linalg.norm(img1), np.linalg.norm(img2)
    ncc_dist = 1.0
    if n1 > 0 and n2 > 0:
        ncc_dist = max(0.0, 1.0 - max(0.0, float(np.sum((img1 / n1) * (img2 / n2)))))
    return (hash_dist * 0.35) + (rgb_dist * 0.35) + (ncc_dist * 0.30)


def select_most_diverse_images(candidates: list, max_k: int = 10, min_distance_threshold: float = 0.28) -> list:
    if not candidates:
        return []
    if len(candidates) == 1:
        return candidates
    selected_indices = [0]
    while len(selected_indices) < min(max_k, len(candidates)):
        best_index, best_min_distance = None, -1.0
        for ci, cand in enumerate(candidates):
            if ci in selected_indices:
                continue
            dist = min(compute_visual_distance(cand["fp"], candidates[si]["fp"]) for si in selected_indices)
            if dist < min_distance_threshold:
                continue
            if dist > best_min_distance:
                best_min_distance, best_index = dist, ci
        if best_index is None:
            break
        selected_indices.append(best_index)
    selected = [candidates[i] for i in selected_indices]
    selected.sort(key=lambda item: item["timestamp"])
    return selected


def run_pass2_diverse_image_extraction(cap, video_fps, total_frames, step, processor, model, device, torch_dtype,
                                       clip_attachments_dir, frame_width, frame_height, stem,
                                       static_thr, reuse_sec, max_images_cap=10, stride=1, beams=2, skip_flags=None):
    import torch
    started = time.time()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    image_prompt = "<CAPTION_TO_PHRASE_GROUNDING> a square photograph, an album artwork, a slide photo, a still picture, a card image"
    candidate_crops, samples, runs, reused, skipped = [], 0, 0, 0, 0
    prev_thumb, prev_run_ts = None, -1e9
    pbar = tqdm(total=max(1, total_frames // step), desc=f"  [Pass 2/2: Visual Scan] [{stem[:12]}]", leave=False)

    frame_idx = 0
    while cap.grab():
        if frame_idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                samples += 1
                timestamp = frame_idx / video_fps
                thumb = frame_thumb(frame)
                if (samples - 1) % stride != 0 or (skip_flags and samples - 1 < len(skip_flags) and skip_flags[samples - 1]):
                    skipped += 1
                elif is_static_frame(thumb, prev_thumb, timestamp, prev_run_ts, static_thr, reuse_sec):
                    reused += 1
                else:
                    runs += 1
                    prev_thumb, prev_run_ts = thumb, timestamp
                    ts_str = format_timestamp(timestamp)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb_frame)
                    inputs = processor(text=image_prompt, images=pil_img, return_tensors="pt").to(device, torch_dtype)
                    with torch.no_grad():
                        gen_ids = model.generate(
                            input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                            max_new_tokens=512, num_beams=beams, do_sample=False)
                    decoded = processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
                    parsed = processor.post_process_generation(decoded, task="<CAPTION_TO_PHRASE_GROUNDING>",
                                                               image_size=(pil_img.width, pil_img.height))
                    for b_idx, bbox in enumerate(parsed.get("<CAPTION_TO_PHRASE_GROUNDING>", {}).get("bboxes", [])):
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        crop_np = rgb_frame[max(0, y1):min(frame_height, y2), max(0, x1):min(frame_width, x2)]
                        if is_strict_still_media_card((x1, y1, x2, y2), frame_width, frame_height, crop_np):
                            cropped_pil = Image.fromarray(crop_np)
                            candidate_crops.append({
                                "pil_img": cropped_pil, "fp": compute_perceptual_fingerprint(cropped_pil),
                                "timestamp": timestamp, "ts_str": ts_str, "b_idx": b_idx})
            pbar.update(1)
        frame_idx += 1
    pbar.close()

    print(f"  --> Extracted {len(candidate_crops)} valid still candidates. Selecting top {max_images_cap} most diverse cards...")
    selection = select_most_diverse_images(candidate_crops, max_k=max_images_cap, min_distance_threshold=0.28)
    saved = []
    for idx, item in enumerate(selection):
        name = f"{stem}_ts{item['ts_str'].replace(':', '_')}_card{item['b_idx']}.png"
        item["pil_img"].save(clip_attachments_dir / name, format="PNG")
        saved.append(name)
        tqdm.write(f"    [Saved Diverse Card {idx+1}/{len(selection)}] {name}")
    stats = {"samples": samples, "model_runs": runs, "reused": reused, "skipped": skipped,
             "time": time.time() - started}
    return saved, stats, selection


def print_stats(label, stats):
    extra = (f" skipped={stats['skipped']}" if stats.get("skipped") else "") + (
        f" motion_skipped={stats['motion_skipped']}" if stats.get("motion_skipped") else "")
    print(f"  [Stats] {label}: samples={stats['samples']} model_runs={stats['model_runs']} "
          f"reused={stats['reused']}{extra} time={stats['time']:.1f}s")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Stage 2: Two-Pass Florence-2 OCR & Diverse Image Extractor")
    parser.add_argument("--video", action="append", required=True, help="Video file path(s) to process")
    parser.add_argument("--explain", action="store_true", help="Write {stem}.florence_ocr_explain.txt")
    parser.add_argument("--from-raw", action="store_true",
                        help="Re-run filtering/merging/verification from saved raw OCR (no model, no Pass 2)")
    parser.add_argument("--no-motion-gate", action="store_true",
                        help="OCR every sample, even moving shots (no motion skipping)")
    parser.add_argument("--keep-scene-text", action="store_true",
                        help="Keep shirt/logo/sign text in the final OCR instead of moving it out")
    parser.add_argument("--keep-captions", action="store_true",
                        help="Keep burned-in caption lines in the final OCR instead of moving them out")
    args = parser.parse_args()

    cfg = load_config()
    paths_cfg = cfg.get("paths", {})
    fl = cfg.get("models", {}).get("florence", {})

    def resolve(value):
        p = Path(value)
        return p if p.is_absolute() else BASE_DIR / p

    artifacts_dir = resolve(paths_cfg.get("artifacts_dir", "artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    catalog_dir = resolve(paths_cfg.get("vault_catalog_dir", "vault_catalog"))
    attachments_root = catalog_dir / "attachments"
    attachments_root.mkdir(parents=True, exist_ok=True)
    known_names_path = resolve(paths_cfg.get("known_names_file", "known_names.txt"))
    vault_dir = paths_cfg.get("obsidian_vault_dir")

    model_id = fl.get("model_id", "microsoft/Florence-2-large")
    sample_interval_sec = fl.get("sample_interval_sec", 0.50)
    max_images_per_video = fl.get("max_images_per_video", 10)
    attn_implementation = fl.get("attn_implementation", "sdpa")
    extract_images_enabled = fl.get("extract_embedded_images", True)
    static_thr = float(fl.get("static_diff_threshold", 1.0))
    reuse_sec = float(fl.get("static_max_reuse_sec", 2.0))
    verify_enabled = bool(fl.get("verify_enabled", True))
    max_review_shots = int(fl.get("max_review_shots", 20))
    card_ocr_enabled = bool(fl.get("card_ocr_enabled", True))
    max_card_lines = int(fl.get("max_card_lines", 100))
    frame_beams = int(fl.get("frame_num_beams", 2))
    card_beams = int(fl.get("card_num_beams", 3))
    pass2_interval = float(fl.get("pass2_interval_sec", 2.0))
    pass2_stride = max(1, int(round(pass2_interval / max(0.05, float(sample_interval_sec)))))
    params = {
        "min_height_ratio": float(fl.get("min_height_ratio", 0.070)),
        "name_min_height_ratio": float(fl.get("name_min_height_ratio", 0.035)),
        "min_persistence": int(fl.get("min_persistence_samples", 2)),
        "merge_window_sec": float(fl.get("merge_window_sec", 30.0)),
        "similarity_threshold": float(fl.get("similarity_threshold", 0.75)),
        "name_similarity_threshold": float(fl.get("name_similarity_threshold", 0.80)),
        "min_zipf": float(fl.get("min_zipf", 2.5)),
        "min_repeat_reads": int(fl.get("min_repeat_reads", 3)),
        "suggestion_cutoff": float(fl.get("suggestion_cutoff", 0.62)),
        "caption_filter": bool(fl.get("caption_filter_enabled", True)) and not args.keep_captions,
        "caption_max_sec": float(fl.get("caption_max_sec", 3.5)),
        "caption_min_lines": int(fl.get("caption_min_lines", 6)),
        "caption_band_width": float(fl.get("caption_band_width", 0.05)),
        "caption_time_align": float(fl.get("caption_time_align", 0.8)),
        "caption_sticky_sec": float(fl.get("caption_sticky_sec", 6.0)),
        "sample_interval": float(sample_interval_sec),
        "motion_gate": bool(fl.get("motion_gate_enabled", True)) and not args.no_motion_gate,
        "motion_diff": float(fl.get("motion_diff_threshold", 8.0)),
        "motion_stable_frac": float(fl.get("motion_stable_edge_frac", 0.004)),
        "motion_heartbeat_sec": float(fl.get("motion_heartbeat_sec", 3.0)),
        "scene_filter": bool(fl.get("scene_text_filter_enabled", True)) and not args.keep_scene_text,
        "scene_tilt_deg": float(fl.get("scene_tilt_deg", 8.0)),
        "watermark_frac": float(fl.get("watermark_frac", 0.25)),
        "doc_text_floor": float(fl.get("doc_text_floor", 0.018)),
        "doc_text_min_lines": int(fl.get("doc_text_min_lines", 4)),
        "scene_move_std": float(fl.get("scene_move_std", 0.03)),
        "join_lines": bool(fl.get("join_stacked_lines", True)),
        "short_ending_zipf": float(fl.get("short_ending_zipf", 4.5)),
        "ui_chrome_keywords": fl.get("ui_chrome_keywords", DEFAULT_UI_CHROME_KEYWORDS),
    }
    known_phrases, known_tokens = load_known_names(known_names_path, vault_dir)
    scene_words = load_scene_words(resolve(paths_cfg.get("scene_words_file", "scene_text_words.txt")))

    print("=" * 65)
    print("[Stage 2 Worker] Two-Pass Florence-2 v12.3 (OCR -> Diverse Visual Deck)")
    print(f"Model:              {model_id}  (beams: frames={frame_beams}, cards={card_beams})")
    print(f"Speed:              sample every {sample_interval_sec}s | Pass 2 every {pass2_stride} sample(s) "
          f"(~{pass2_stride * float(sample_interval_sec):g}s)")
    print(f"Max Images / Video: {max_images_per_video} (Max-Min Diversity Selection)")
    print(f"Pass 2 Enabled:     {extract_images_enabled and not args.from_raw} (card OCR: {card_ocr_enabled})")
    print(f"Static-frame skip:  diff < {static_thr} (re-run at least every {reuse_sec}s)")
    print(f"Name-aware filters: name height >= {params['name_min_height_ratio']*100:.1f}% "
          f"(other text >= {params['min_height_ratio']*100:.1f}%), persistence >= {params['min_persistence']} sample(s), "
          f"merge window {params['merge_window_sec']}s")
    print(f"Line joining:       {'on' if params['join_lines'] else 'off'} | short-ending check: "
          f"{'off' if params['short_ending_zipf'] <= 0 else 'zipf < ' + str(params['short_ending_zipf'])}")
    print(f"Motion gate:        {'on' if params['motion_gate'] else 'OFF'} "
          f"(skip when change >= {params['motion_diff']} on both sides and no stable text edges; "
          f"heartbeat {params['motion_heartbeat_sec']}s)")
    print(f"Scene-text filter:  {'on' if params['scene_filter'] else 'OFF'} "
          f"(tilt >= {params['scene_tilt_deg']} deg, move >= {params['scene_move_std']}, listed words: {len(scene_words[0])})")
    print(f"Caption filter:     {'on' if params['caption_filter'] else 'OFF'} "
          f"(appearances <= {params['caption_max_sec']}s, slow captions in band <= {params['caption_sticky_sec']}s, band of >= {params['caption_min_lines']})")
    print(f"Verification [?]:   {'on' if verify_enabled else 'off'} | word list: "
          f"{'wordfreq' if HAVE_WORDFREQ else 'not installed (pip install wordfreq)'} | "
          f"known names: {len(known_phrases)} | repeat reads needed: {params['min_repeat_reads']}")
    print(f"Mode:               {'--from-raw (no model)' if args.from_raw else 'full run'}")
    print(f"Videos Queue:       {len(args.video)}")
    print("=" * 65)

    loaded = {}

    def get_model():
        if not loaded:
            import torch
            from transformers import AutoProcessor, AutoModelForCausalLM
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            print(f"\n--> Loading {model_id} onto {device}...")
            processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=dtype, trust_remote_code=True,
                attn_implementation=attn_implementation).to(device).eval()
            loaded.update(processor=processor, model=model, device=device, dtype=dtype)
        return loaded["processor"], loaded["model"], loaded["device"], loaded["dtype"]

    failures = 0
    for vid_str in args.video:
        vid_path = Path(vid_str)
        if not vid_path.exists():
            print(f"Warning: File not found: {vid_path}. Skipping.")
            continue
        if vid_path.suffix.lower() == ".part":
            print(f"  Error: {vid_path.name} is an incomplete download (.part). Skipping.")
            failures += 1
            continue
        if re.search(r"\.f\d+\.", vid_path.name):
            print(f"  Warning: {vid_path.name} looks like an unmerged yt-dlp format stream.")

        stem = vid_path.stem
        clip_dir = artifacts_dir / stem
        clip_dir.mkdir(parents=True, exist_ok=True)
        out_ts = clip_dir / f"{stem}.florence_ocr.txt"
        out_plain = clip_dir / f"{stem}.florence_ocr_text.txt"
        out_images_json = clip_dir / f"{stem}.extracted_images.json"
        out_raw = clip_dir / f"{stem}.florence_ocr_raw.json"
        out_cards = clip_dir / f"{stem}.florence_ocr_cards.json"
        out_captions = clip_dir / f"{stem}.florence_ocr_captions.txt"
        out_scene = clip_dir / f"{stem}.florence_ocr_scene_text.txt"
        out_names = clip_dir / f"{stem}.florence_ocr_names.json"
        out_explain = clip_dir / f"{stem}.florence_ocr_explain.txt"
        out_review_txt = clip_dir / f"{stem}.florence_ocr_review.txt"
        out_review_json = clip_dir / f"{stem}.florence_ocr_review.json"
        corrections_path = clip_dir / f"{stem}.florence_ocr_corrections.txt"
        clip_attachments_dir = attachments_root / stem

        print(f"\nProcessing: {vid_path.name}")
        samples, cap, stats1, cards = None, None, None, []
        use_raw = args.from_raw and out_raw.is_file()
        if args.from_raw and not use_raw:
            print("  No saved raw OCR for this video; running the full pass instead.")

        if use_raw:
            samples = json.loads(out_raw.read_text(encoding="utf-8"))["samples"]
            print(f"  Loaded {len(samples)} raw OCR samples from {out_raw.name}")
            if out_cards.is_file():
                cards = json.loads(out_cards.read_text(encoding="utf-8"))
                print(f"  Loaded OCR of {len(cards)} still card(s) from {out_cards.name}")
        else:
            cap = cv2.VideoCapture(str(vid_path))
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if video_fps <= 0 or total_frames <= 0:
                print(f"  Error: Could not read video metadata from {vid_path.name}. Skipping.")
                cap.release()
                failures += 1
                continue
            step = max(1, int(round(video_fps * sample_interval_sec)))
            processor, model, device, dtype = get_model()
            samples, frames_read, stats1 = collect_raw_ocr(
                cap, video_fps, total_frames, step, frame_h, processor, model, device, dtype,
                static_thr, reuse_sec, stem, beams=frame_beams,
                motion={"enabled": params["motion_gate"], "diff": params["motion_diff"],
                        "stable_frac": params["motion_stable_frac"], "heartbeat_sec": params["motion_heartbeat_sec"]})
            if frames_read < 0.9 * total_frames:
                print(f"  Error: video ended early (decoded {frames_read} of {total_frames} frames). "
                      f"The file is truncated or damaged. No outputs written for {vid_path.name}.")
                cap.release()
                failures += 1
                continue
            out_raw.write_text(json.dumps({"video": vid_path.name, "step": step, "samples": samples}),
                               encoding="utf-8")

            images = []
            if extract_images_enabled:
                clip_attachments_dir.mkdir(parents=True, exist_ok=True)
                images, stats2, selection = run_pass2_diverse_image_extraction(
                    cap, video_fps, total_frames, step, processor, model, device, dtype,
                    clip_attachments_dir, frame_w, frame_h, stem, static_thr, reuse_sec,
                    max_images_cap=max_images_per_video, stride=pass2_stride, beams=frame_beams,
                    skip_flags=[s.get("skipped") == "motion" for s in samples])
                print(f"  \u2713 Pass 2 Complete: {len(images)} diverse still cards saved (Cap: {max_images_per_video}).")
                print_stats("Pass 2", stats2)
                if card_ocr_enabled and selection:
                    cards = ocr_cards(selection, images, processor, model, device, dtype, max_card_lines, beams=card_beams)
                    print(f"  \u2713 Card OCR: {sum(len(c['lines']) for c in cards)} line(s) from {len(cards)} card(s).")
            out_cards.write_text(json.dumps(cards, indent=2, ensure_ascii=False), encoding="utf-8")
            out_images_json.write_text(json.dumps(images, indent=2), encoding="utf-8")
            cap.release()

        verifier, corrections = None, load_corrections(corrections_path)
        segments = load_transcript_segments(clip_dir / f"{stem}.transcript.txt")
        if verify_enabled:
            transcript_tokens = load_transcript_tokens(clip_dir / f"{stem}.transcript.txt")
            if not transcript_tokens:
                print("  Note: no Stage 1 transcript found; transcript evidence unavailable.")
            verifier = Verifier(transcript_tokens, known_phrases, known_tokens,
                                params["min_zipf"], params["min_repeat_reads"], params["suggestion_cutoff"],
                                params["short_ending_zipf"])
        result = build_ocr_result(samples, params, verifier, corrections, segments, cards, scene_words)
        kept, captions, scene = result["kept"], result["captions"], result["scene"]
        flagged = [c for c in kept if not c.get("verified", True)]
        if not kept:
            out_ts.write_text("[No prominent editor-overlay text detected]", encoding="utf-8")
            out_plain.write_text("[No prominent editor-overlay text detected]", encoding="utf-8")
        else:
            out_ts.write_text("\n".join(f"[{format_timestamp(c['first_ts'])}] {marked(c)}" for c in kept),
                              encoding="utf-8")
            out_plain.write_text("\n".join(marked(c) for c in kept), encoding="utf-8")
        out_captions.write_text(
            "\n".join(f"[{format_timestamp(c['first_ts'])}] {c['canonical']}  ({c['caption_reason']})" for c in captions)
            or "[No burned-in captions detected]", encoding="utf-8")
        out_scene.write_text(
            "\n".join(f"[{format_timestamp(c['first_ts'])}] {c['canonical']}  "
                      f"(tilt={c['scene_metrics']['tilt']}, move={c['scene_metrics']['move_std']}, "
                      f"caps={c['scene_metrics']['short_caps']}, recurs={c['scene_metrics']['recurs']}, "
                      f"listed={c['scene_metrics']['listed']})" for c in scene)
            or "[No scene text separated]", encoding="utf-8")
        out_names.write_text(json.dumps(names_payload(result), indent=2, ensure_ascii=False), encoding="utf-8")
        for c in kept:
            tqdm.write(f"    [OCR] [{format_timestamp(c['first_ts'])}] {marked(c)}")
        print(f"  \u2713 Pass 1 Complete: {len(kept)} on-screen segment(s) kept "
              f"({len(names_payload(result))} proper-noun candidates, "
              f"{sum(1 for c in kept if c.get('has_card'))} backed by still cards).")
        if stats1:
            print_stats("Pass 1", stats1)
            if params["motion_gate"]:
                print(f"  [Motion] {stats1['motion_skipped']} of {stats1['samples']} sample(s) skipped as moving shots "
                      f"(marked in {out_raw.name}; --no-motion-gate to disable)")
        dropped_raw = sum(v[0] for v in result["raw_drops"].values())
        print(f"  [Filter] {dropped_raw} line(s) dropped before merging, {len(result['dropped'])} cluster(s) dropped as too brief.")
        if result["doc_admitted"]:
            print(f"  [Doc] {result['doc_admitted']} small line(s) admitted from aligned text blocks "
                  f"(height >= {params['doc_text_floor']})")
        if params["scene_filter"]:
            print(f"  [Scene] {len(scene)} shirt/logo/sign line(s) moved to {out_scene.name}")
        if params["caption_filter"]:
            print(f"  [Captions] {len(captions)} burned-in caption line(s) moved to {out_captions.name}")

        if verify_enabled:
            shots = 0
            if flagged:
                clip_attachments_dir.mkdir(parents=True, exist_ok=True)
                shots = capture_review_shots(vid_path, flagged, clip_attachments_dir, stem, max_review_shots)
            out_review_txt.write_text(render_review(stem, flagged), encoding="utf-8")
            out_review_json.write_text(json.dumps(review_payload(flagged), indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  [Verify] {len(kept) - len(flagged)} verified, {len(flagged)} marked [?]; "
                  f"{shots} review screenshot set(s) -> {out_review_txt.name}")
        if args.explain:
            out_explain.write_text(render_explain(stem, result, params), encoding="utf-8")
            print(f"  [Explain] -> {out_explain.name}")

    if failures:
        print(f"\nStage 2 Florence Worker finished with {failures} failed video(s).")
        sys.exit(1)
    print("\nStage 2 Florence Worker completed successfully.")


if __name__ == "__main__":
    main()
