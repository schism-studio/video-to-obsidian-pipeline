"""Stage 4: Protocol Synthesis Worker. (marker: Stage 4 v5.1 tone)

Runs with or without --video arguments. If target videos are supplied, Stage 4
matches their stems to artifact folders. If no targets are supplied, it scans
all artifact folders recursively and synthesizes every complete artifact set.

A complete set contains:
  <stem>.transcript.txt
  <stem>.florence_ocr.txt
  <stem>.analysis.json

Incomplete folders are logged and skipped. No placeholder evidence is used.

v2 change (only): each note gets a "Source Artifacts" section with file:/// links
to the artifacts folder, each sidecar file, and the cards folder, plus
artifacts_dir / stem / artifacts_uri properties in the frontmatter.

v3 change: re-running Stage 4 never loses your writing. If a note for the same
stem already exists in the vault, it is updated IN PLACE (same file name), your
"Human Analysis & Revisit Notes" text is carried over unchanged, and the old
note is first backed up to <pipeline>/_backups/notes/.

v4 change: fixed two-field categorization. "category" (topic, wikilinked) and "format"
(tutorial, resource roundup, ...) must come from categories.txt (written with ~90 topics
and 17 formats on first run; edit freely). Off-list answers are mapped via aliases and
fuzzy matching, else stored as "Other" with category_review: true. Also fixed the
bracket-glob bug that hid "Other" sidecar links for clip names containing [ ].

v5.1 change: tone check in the prompt (comedy/satire is categorised as such and the
summary says so), sharper comedy/opinion definitions, Key Takeaways hidden when empty.

v5 change: friendlier Obsidian layout. Summary callout; empty sections hidden;
Source Artifacts collapsed into one callout (core / filter outputs / debug files);
gallery rows of 3; frontmatter drops artifacts_uri and adds created; tags limited to
3-6 and the prompt tells the model to ignore hook or unrelated footage.
"""

import argparse
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"

EMPTY_VALUES = {"", "none", "n/a", "unknown", "unknown creator", "null"}
CASUAL_FIRST_NAMES = {
    "john", "mike", "dave", "sarah", "alex", "chris", "matt", "josh",
    "sam", "dan", "steve", "tom", "ben", "mark", "paul", "luke", "guy",
    "bro", "man",
}


DEFAULT_TOPICS = [
    ("Music production", "Making music: DAWs, beats, composition, arrangement, synths, sampling."),
    ("Mixing & mastering", "Mixing, mastering, EQ, compression, loudness, delivery standards."),
    ("Sound design", "Creating sounds: synthesis, foley, SFX, audio effects, ambience."),
    ("Audio post-production", "Dialogue editing, film and video mixing, ADR, restoration, broadcast audio."),
    ("Audio plugins & DAWs", "Specific plugins, DAWs, VSTs, audio software and hardware tools."),
    ("Audio hardware & studio gear", "Interfaces, monitors, microphones, controllers, studio setup and acoustics."),
    ("Music theory & education", "Theory, ear training, instrument technique, learning music."),
    ("Music discovery & culture", "Artists, albums, genres, playlists, music news, scenes and recommendations."),
    ("Music history & musicology", "Historical and scholarly study of music, composers, recordings and eras."),
    ("Live performance & DJing", "Performing, DJ sets, touring, live sound."),
    ("Podcasting & voice", "Podcast production, voice work, narration, voice tools."),
    ("Software development", "Programming, code, languages, architecture, debugging."),
    ("C++ & JUCE development", "C++ and JUCE audio-plugin and application development."),
    ("Python & scripting", "Python, scripts, automation code, data processing."),
    ("Git & version control", "Git, branching, GitHub, release workflows, CI."),
    ("Build systems & packaging", "CMake, compilers, installers, release packaging, dependency management."),
    ("Web development", "Websites, front end, back end, hosting, web frameworks."),
    ("Databases & data", "Databases, spreadsheets, data analysis, data tools."),
    ("DevOps & self-hosting", "Servers, Docker, home labs, self-hosted services, networking setups."),
    ("Cybersecurity & privacy", "Security, privacy, scams, malware, account protection."),
    ("Open-source software", "Free and open-source projects, licenses, community tools."),
    ("AI tools & models", "Using AI models and apps: LLMs, image, video and voice generators."),
    ("Local AI & GPU workflows", "Running models locally, GPUs, quantization, inference setups."),
    ("Prompting & AI workflows", "Prompt techniques, agents, AI-assisted workflows and automation."),
    ("AI news & ethics", "AI industry news, policy, safety, copyright and ethics."),
    ("Machine learning & research", "ML theory, papers, training, datasets."),
    ("Video editing", "Editing video, DaVinci Resolve, Premiere, cuts, pacing."),
    ("Color grading & VFX", "Color correction, grading, visual effects, motion graphics."),
    ("Filmmaking & cinematography", "Directing, cameras, lighting, shot craft, film production."),
    ("Photography", "Photos, cameras, lenses, editing, composition."),
    ("Animation & 3D", "2D and 3D animation, Blender, modelling, rigging, anime production."),
    ("Graphic design & art", "Illustration, design, typography, digital and traditional art."),
    ("Video processing & codecs", "FFmpeg, encoding, formats, conversion, upscaling, compression."),
    ("Media libraries & organization", "Organizing, tagging and archiving media, metadata, library managers."),
    ("Streaming & live broadcasting", "Live streaming, OBS, overlays, chat tools, stream setups."),
    ("Creator tools & growth", "Tools and tactics for content creators, audience growth, monetization."),
    ("Social media & platforms", "How platforms work: features, algorithms, trends and changes on social networks. Not for content that merely appears on social media."),
    ("Automation & bots", "Bots, chat automation, workflows, macros, scheduled tasks."),
    ("Gaming", "Video games in general: gameplay, news, reviews, culture."),
    ("Emulation & retro gaming", "Emulators, ROMs, retro consoles, graphics backends, preservation."),
    ("PC gaming & handhelds", "PC games, handheld PCs, performance tuning, settings."),
    ("Game development", "Making games: engines, design, modding."),
    ("PC building & hardware", "Building and testing PCs, components, benchmarks, cooling."),
    ("Computer troubleshooting", "Fixing hardware, drivers, Windows and software problems."),
    ("Operating systems", "Windows, Linux, macOS settings, tips and customization."),
    ("Mobile & gadgets", "Phones, tablets, wearables, consumer electronics."),
    ("Consumer tech news & reviews", "Tech product news, launches and reviews."),
    ("Networking & internet", "Wi-Fi, routers, ISPs, VPNs, protocols."),
    ("Web resources & utilities", "Useful websites, free online tools and utilities."),
    ("Productivity & note-taking", "Obsidian, knowledge management, workflows, task systems."),
    ("Education & study tools", "Learning, studying, courses, study aids, academic help."),
    ("Languages & linguistics", "Learning languages, linguistics, translation."),
    ("History", "Historical events, eras, people and research."),
    ("Archaeology & ancient world", "Ancient civilizations, artifacts, archaeology."),
    ("Military & war history", "Wars, battles, weapons, military technology and strategy."),
    ("Politics & government", "Politics, elections, policy, government and law."),
    ("World news & current events", "News events, geopolitics, breaking stories."),
    ("Economics & finance", "Markets, investing, economy, personal finance."),
    ("Business & entrepreneurship", "Starting and running a business, marketing, sales, careers."),
    ("Freelancing & client work", "Client services, pricing, contracts, independent work."),
    ("Law & copyright", "Legal issues, licensing, copyright, contracts."),
    ("Science & nature", "General science, biology, physics, chemistry, environment."),
    ("Space & astronomy", "Space, astronomy, spaceflight, cosmology."),
    ("Math & logic", "Mathematics, puzzles, logic and statistics."),
    ("Engineering & DIY", "Electronics, repairs, building things, maker projects."),
    ("Electronics & embedded", "Circuits, microcontrollers, Arduino, soldering, hardware hacking."),
    ("Cars & transportation", "Cars, motorcycles, planes, trains, transport."),
    ("Home & lifestyle", "Home, decor, cooking, gardening, everyday life."),
    ("Food & cooking", "Recipes, restaurants, techniques."),
    ("Health & medicine", "Medical information, conditions, treatments, public health."),
    ("Fitness & sports training", "Exercise, training programs, nutrition for sport."),
    ("Mental health & wellness", "Stress, sleep, relaxation, mindfulness, therapy."),
    ("Sports", "Sports news, games, athletes, leagues."),
    ("Film & TV", "Movies, series, reviews, trailers, industry news."),
    ("Anime & manga", "Anime, manga, Japanese pop culture."),
    ("Books & literature", "Books, authors, reading, writing craft."),
    ("Comedy & memes", "Comedy bits, satire, sarcasm, ironic or joking takes, skits, stand-up, memes and viral humor. Use this when the speaker is performing or joking, whatever the subject of the joke."),
    ("Celebrity & pop culture", "Celebrities, entertainment news, trends."),
    ("Travel & places", "Travel, locations, geography, local guides."),
    ("Culture & society", "Social issues, sociology, culture, religion and philosophy."),
    ("Psychology & self-improvement", "Habits, motivation, psychology, personal growth."),
    ("Shopping & deals", "Products, deals, buying guides, price comparisons."),
    ("Fashion & beauty", "Clothing, style, grooming, cosmetics."),
    ("Pets & animals", "Pets, wildlife, animal care."),
    ("Parenting & family", "Children, family life, relationships."),
    ("Careers & jobs", "Job searching, workplace advice, industry careers."),
    ("Personal story or vlog", "Personal experiences, daily life, opinions about the creator's own life."),
    ("Promotional or advertisement", "Primarily selling a product, service, course or channel."),
    ("Other", "Fits none of the above after honest consideration."),
]

DEFAULT_FORMATS = [
    ("Tutorial", "Teaches how to complete a task step by step."),
    ("Tips & tricks", "A set of short techniques or hacks, not a full procedure."),
    ("Resource roundup", "A list of websites, tools, apps, plugins or links worth knowing."),
    ("Demo or walkthrough", "Shows a product, feature or workflow in action."),
    ("Review", "Evaluates a product, service, album, film or game."),
    ("Comparison", "Compares two or more options against each other."),
    ("News or announcement", "Reports an event, release or update."),
    ("Explainer", "Explains how or why something works or happened."),
    ("Opinion or commentary", "A sincere personal take, argument or reaction. Not for jokes, satire or comedy bits."),
    ("Interview or discussion", "Conversation between people or a panel."),
    ("Case study or breakdown", "Analyzes a specific project, song, scene or event in depth."),
    ("Showcase or highlight", "Shows off work, results, performances or clips."),
    ("Challenge or experiment", "Tests something or tries a challenge."),
    ("Story or vlog", "Narrative, personal story or day-in-the-life."),
    ("Entertainment or comedy", "Made mainly to entertain: comedy bits, satire, sarcasm, skits, pranks, jokes. Use this when the speaker is joking, even if the subject is serious."),
    ("Promotion or advertisement", "Mainly promotes a product, service or channel."),
    ("Other", "Fits none of the above."),
]

TOPIC_ALIASES = {
    "music": "Music discovery & culture", "ai": "AI tools & models", "artificial intelligence": "AI tools & models",
    "technology": "Consumer tech news & reviews", "tech": "Consumer tech news & reviews", "programming": "Software development",
    "coding": "Software development", "websites": "Web resources & utilities", "web tools": "Web resources & utilities",
    "tools": "Web resources & utilities", "software": "Audio plugins & DAWs", "audio": "Audio post-production",
    "video": "Video editing", "movies": "Film & TV", "tv": "Film & TV", "games": "Gaming", "video games": "Gaming",
    "education": "Education & study tools", "study": "Education & study tools", "science": "Science & nature",
    "finance": "Economics & finance", "business": "Business & entrepreneurship", "health": "Health & medicine",
    "news": "World news & current events", "politics": "Politics & government", "uncategorized": "Other",
    "general": "Other", "mixing": "Mixing & mastering", "audio mixing": "Mixing & mastering", "mastering": "Mixing & mastering",
    "audio production": "Music production", "music theory": "Music theory & education", "plugins": "Audio plugins & DAWs",
    "vst": "Audio plugins & DAWs", "git": "Git & version control", "github": "Git & version control", "python": "Python & scripting",
    "c++": "C++ & JUCE development", "juce": "C++ & JUCE development", "streaming": "Streaming & live broadcasting",
    "obs": "Streaming & live broadcasting", "emulation": "Emulation & retro gaming", "retro gaming": "Emulation & retro gaming",
    "pc building": "PC building & hardware", "hardware": "PC building & hardware", "privacy": "Cybersecurity & privacy",
    "security": "Cybersecurity & privacy", "productivity": "Productivity & note-taking", "obsidian": "Productivity & note-taking",
    "anime": "Anime & manga", "manga": "Anime & manga", "movies and tv": "Film & TV", "relaxation": "Mental health & wellness",
    "wellness": "Mental health & wellness", "history of music": "Music history & musicology", "misc": "Other", "miscellaneous": "Other",
}
FORMAT_ALIASES = {
    "how-to": "Tutorial", "how to": "Tutorial", "guide": "Tutorial", "lesson": "Tutorial", "walkthrough": "Demo or walkthrough",
    "demo": "Demo or walkthrough", "list": "Resource roundup", "tools": "Resource roundup", "resources": "Resource roundup",
    "tips": "Tips & tricks", "hacks": "Tips & tricks", "news": "News or announcement", "announcement": "News or announcement",
    "opinion": "Opinion or commentary", "commentary": "Opinion or commentary", "interview": "Interview or discussion",
    "discussion": "Interview or discussion", "vlog": "Story or vlog", "story": "Story or vlog", "ad": "Promotion or advertisement",
    "advertisement": "Promotion or advertisement", "comedy": "Entertainment or comedy", "entertainment": "Entertainment or comedy",
    "showcase": "Showcase or highlight", "explanation": "Explainer", "breakdown": "Case study or breakdown", "case study": "Case study or breakdown",
}


def taxonomy_file_text() -> str:
    lines = ["# categories.txt - edit freely. One entry per line: Name | one-line definition",
             "# Sections: [topics] become [[wikilinks]]; [formats] are plain labels.", "", "[topics]"]
    lines += [f"{n} | {d}" for n, d in DEFAULT_TOPICS]
    lines += ["", "[formats]"] + [f"{n} | {d}" for n, d in DEFAULT_FORMATS]
    return "\n".join(lines) + "\n"


def load_taxonomy(path: Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Read categories.txt (written with defaults on first run). Falls back to built-ins."""
    try:
        if not path.is_file():
            path.write_text(taxonomy_file_text(), encoding="utf-8")
        topics, formats, section = [], [], None
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.casefold() in ("[topics]", "[formats]"):
                section = line.casefold()
                continue
            name, _, definition = line.partition("|")
            name, definition = name.strip(), definition.strip()
            if name and section == "[topics]":
                topics.append((name, definition))
            elif name and section == "[formats]":
                formats.append((name, definition))
        if topics and formats:
            return topics, formats
    except Exception as exc:
        print(f"Notice: could not read categories file ({exc}). Using built-in lists.")
    return list(DEFAULT_TOPICS), list(DEFAULT_FORMATS)


def resolve_choice(value: Any, options: list[tuple[str, str]], aliases: dict[str, str], fallback: str) -> tuple[str, bool]:
    """Map a model answer onto the allowed list. Returns (name, exact_or_alias_match)."""
    import difflib
    names = [n for n, _ in options]
    lookup = {n.casefold(): n for n in names}
    raw = re.sub(r"^\[\[|\]\]$", "", clean_text(value)).strip()
    key = raw.casefold()
    if key in lookup:
        return lookup[key], True
    alias = aliases.get(key)
    if alias and alias.casefold() in lookup:
        return lookup[alias.casefold()], True
    close = difflib.get_close_matches(key, list(lookup), n=1, cutoff=0.82)
    if close:
        return lookup[close[0]], True
    return (fallback if fallback in names else names[-1]), False


def taxonomy_prompt_block(topics: list[tuple[str, str]], formats: list[tuple[str, str]]) -> str:
    t = "\n".join(f"- {n}: {d}" for n, d in topics)
    f = "\n".join(f"- {n}: {d}" for n, d in formats)
    return f"ALLOWED TOPICS (category):\n{t}\n\nALLOWED FORMATS (format):\n{f}"


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Notice: Could not parse config.json ({exc}). Using defaults.")
        return {}


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|]', "", str(name))
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".")
    return (cleaned or "Untitled Video Analysis")[:120]


def clean_json_response(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {"raw_output": raw_text}
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start:end + 1])
                return parsed if isinstance(parsed, dict) else {"raw_output": raw_text}
            except json.JSONDecodeError:
                pass
    return {"raw_output": raw_text}


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def clean_text(value: Any) -> str:
    return str(value or "").strip().strip("`").strip()


def unique_nonempty(values: Iterable[Any]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = clean_text(value)
        normalized = text.casefold()
        if text and normalized not in EMPTY_VALUES and normalized not in seen:
            output.append(text)
            seen.add(normalized)
    return output


def wrap_wikilink(item: Any) -> str:
    cleaned = clean_text(item)
    raw = re.sub(r"^\[\[|\]\]$", "", cleaned).strip()
    if not raw or raw.casefold() in EMPTY_VALUES:
        return ""
    return f"[[{raw}]]"


def filter_valid_person_link(name: Any) -> str:
    raw = re.sub(r"[\[\]]", "", clean_text(name)).strip()
    if not raw or raw.casefold() in EMPTY_VALUES:
        return ""
    words = raw.split()
    if len(words) == 1 and (raw.casefold() in CASUAL_FIRST_NAMES or len(raw) <= 4):
        return ""
    return wrap_wikilink(raw)


def format_date_wikilink(date_value: Any) -> str:
    raw = clean_text(date_value)
    if not raw or raw.casefold() in EMPTY_VALUES:
        return ""
    iso_date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", raw)
    if iso_date:
        return f"[[{iso_date.group(0)}]]"
    if re.fullmatch(r"\s*(?:19|20)\d{2}\s*", raw):
        return f"[[{raw.strip()}]]"
    return wrap_wikilink(raw)


def format_timeline_item(item: Any) -> str:
    if isinstance(item, dict):
        timestamp = clean_text(item.get("timestamp", "")).strip("[] ")
        claim = clean_text(item.get("claim") or item.get("event") or item.get("description"))
        return f"[{timestamp}] {claim}" if timestamp and claim else (claim or timestamp)
    return clean_text(item)


def normalize_resources(value: Any) -> dict[str, list[str]]:
    groups = {
        "Media": [],
        "Websites & Documentation": [],
        "Tools & Downloads": [],
        "Related Topics": [],
    }
    if isinstance(value, dict):
        aliases = {
            "media": "Media",
            "websites": "Websites & Documentation",
            "websites_and_documentation": "Websites & Documentation",
            "documentation": "Websites & Documentation",
            "tools": "Tools & Downloads",
            "downloads": "Tools & Downloads",
            "tools_and_downloads": "Tools & Downloads",
            "related_topics": "Related Topics",
            "topics": "Related Topics",
        }
        for key, entries in value.items():
            normalized_key = str(key).casefold().replace(" ", "_")
            group = aliases.get(normalized_key, "Related Topics")
            groups[group].extend(unique_nonempty(ensure_list(entries)))
    else:
        groups["Related Topics"].extend(unique_nonempty(ensure_list(value)))
    return {name: unique_nonempty(entries) for name, entries in groups.items() if entries}


def format_resource(resource: str) -> str:
    text = resource.strip()
    if text.startswith(("http://", "https://")):
        return f"- [{text}]({text})"
    if "." in text and " " not in text and not text.startswith("[["):
        return f"- [{text}](https://{text})"
    return f"- {text}"


def path_uri(path: Path) -> str:
    """Absolute file:/// URI; as_uri() percent-encodes spaces, [ ] and ( )."""
    try:
        return path.resolve().as_uri()
    except Exception:
        return ""


ARTIFACT_LABELS = [
    (".transcript.txt", "Transcript", "core"),
    (".florence_ocr.txt", "On-screen OCR", "core"),
    (".analysis.json", "Visual analysis", "core"),
    (".final.json", "Final JSON", "core"),
    (".florence_ocr_captions.txt", "Captions", "filters"),
    (".florence_ocr_scene_text.txt", "Scene text", "filters"),
    (".florence_ocr_review.txt", "OCR review", "filters"),
    (".florence_ocr_names.json", "Names", "filters"),
    (".florence_ocr_explain.txt", "Explain", "debug"),
    (".florence_ocr_raw.json", "Raw OCR", "debug"),
    (".florence_ocr_cards.json", "Cards OCR", "debug"),
    (".florence_ocr_review.json", "Review JSON", "debug"),
    (".florence_ocr_text.txt", "OCR text", "debug"),
    (".plain_text.txt", "Plain text", "debug"),
    (".extracted_images.json", "Image list", "debug"),
]


def build_artifact_section(artifact_folder: Path, stem: str, cards_dir: Path | None) -> list[str]:
    """Collapsed callout: one line of core links, one of filter outputs, one of debug files."""
    groups: dict[str, list[str]] = {"core": [], "filters": [], "debug": []}
    folder_uri = path_uri(artifact_folder)
    if folder_uri:
        groups["core"].append(f"[Folder]({folder_uri}/)")
    if cards_dir is not None and cards_dir.is_dir():
        uri = path_uri(cards_dir)
        if uri:
            groups["core"].append(f"[Cards]({uri}/)")
    known: set[str] = set()
    for suffix, label, group in ARTIFACT_LABELS:
        candidate = artifact_folder / f"{stem}{suffix}"
        if candidate.is_file():
            uri = path_uri(candidate)
            if uri:
                groups[group].append(f"[{label}]({uri})")
                known.add(candidate.name)
    if artifact_folder.is_dir():
        for other in sorted(artifact_folder.iterdir()):
            if other.is_file() and other.name.startswith(stem) and other.name not in known:
                uri = path_uri(other)
                if uri:
                    label = other.name[len(stem):].lstrip(".") or other.name
                    groups["debug"].append(f"[{label}]({uri})")
    lines = ["", "> [!info]- Source Artifacts"]
    lines.append("> " + " \u00b7 ".join(groups["core"]))
    if groups["filters"]:
        lines.append(">")
        lines.append("> **Filter outputs:** " + " \u00b7 ".join(groups["filters"]))
    if groups["debug"]:
        lines.append(">")
        lines.append("> **Debug files:** " + " \u00b7 ".join(groups["debug"]))
    return lines


HUMAN_HEADER = "## Human Analysis & Revisit Notes"
HUMAN_RE = re.compile(
    r"^## Human Analysis & Revisit Notes[ \t]*\r?\n(.*?)(?=\r?\n---\r?\n\r?\n> \[!NOTE\]- Source Data Logs|\Z)",
    re.S | re.M,
)


def find_existing_note(catalog_dir: Path, stem: str, raw_filename: str) -> Path | None:
    """Find a note already generated for this clip (matches stem/source_video in frontmatter)."""
    wanted = {stem, raw_filename}
    for note in sorted(catalog_dir.rglob("*.md")):
        if "attachments" in note.parts:
            continue
        try:
            head = note.read_text(encoding="utf-8", errors="ignore")[:3000]
        except Exception:
            continue
        if not head.startswith("---"):
            continue
        front = head.split("\n---", 1)[0]
        for key in ("stem", "source_video"):
            match = re.search(rf'^{key}:\s*"(.*)"\s*$', front, re.M)
            if match and match.group(1) in wanted:
                return note
    return None


def carry_over_human_section(new_note: str, old_note_text: str) -> str:
    old = HUMAN_RE.search(old_note_text)
    if not old:
        return new_note
    preserved = old.group(1)
    return HUMAN_RE.sub(lambda m: f"{HUMAN_HEADER}\n{preserved}", new_note, count=1)


def backup_note(note_path: Path, backup_root: Path) -> Path:
    backup_root.mkdir(parents=True, exist_ok=True)
    target = backup_root / f"{note_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}.md"
    shutil.copy2(note_path, target)
    return target


def artifact_triplet_for_folder(folder: Path) -> tuple[str, tuple[Path, Path, Path]] | None:
    """Return a valid artifact stem and its required paths, if this folder has one."""
    if not folder.is_dir():
        return None

    transcript_files = sorted(folder.glob("*.transcript.txt"))
    for transcript_path in transcript_files:
        suffix = ".transcript.txt"
        stem = transcript_path.name[:-len(suffix)]
        ocr_path = folder / f"{stem}.florence_ocr.txt"
        analysis_path = folder / f"{stem}.analysis.json"
        if ocr_path.is_file() and analysis_path.is_file():
            return stem, (transcript_path, ocr_path, analysis_path)
    return None


def scan_complete_artifacts(artifacts_dir: Path) -> list[tuple[str, Path, tuple[Path, Path, Path]]]:
    """Recursively find all folders that contain a complete artifact triplet."""
    if not artifacts_dir.is_dir():
        return []

    jobs: list[tuple[str, Path, tuple[Path, Path, Path]]] = []
    seen: set[tuple[Path, str]] = set()
    for folder in [artifacts_dir, *sorted(path for path in artifacts_dir.rglob("*") if path.is_dir())]:
        triplet = artifact_triplet_for_folder(folder)
        if triplet is None:
            continue
        stem, paths = triplet
        key = (folder.resolve(), stem)
        if key not in seen:
            jobs.append((stem, folder, paths))
            seen.add(key)
    return jobs


def find_jobs_for_targets(
    artifacts_dir: Path,
    target_videos: list[str],
) -> tuple[list[tuple[str, Path, tuple[Path, Path, Path]]], list[str]]:
    """Find complete artifact folders matching supplied --video stems."""
    all_jobs = scan_complete_artifacts(artifacts_dir)
    jobs_by_stem: dict[str, list[tuple[str, Path, tuple[Path, Path, Path]]]] = {}
    for job in all_jobs:
        jobs_by_stem.setdefault(job[0], []).append(job)

    selected: list[tuple[str, Path, tuple[Path, Path, Path]]] = []
    missing: list[str] = []
    used: set[tuple[Path, str]] = set()
    for video_string in target_videos:
        video_path = Path(video_string)
        matches = jobs_by_stem.get(video_path.stem, [])
        if not matches:
            missing.append(video_path.name)
            continue
        for stem, folder, triplet in matches:
            key = (folder.resolve(), stem)
            if key not in used:
                selected.append((stem, folder, triplet))
                used.add(key)
    return selected, missing


def load_image_crops(artifact_folder: Path, stem: str) -> list[str]:
    image_json_path = artifact_folder / f"{stem}.extracted_images.json"
    if not image_json_path.is_file():
        return []
    try:
        payload = json.loads(image_json_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(payload, dict):
        payload = payload.get("images", payload.get("image_crops", []))
    return unique_nonempty(ensure_list(payload))


def source_video_name(artifact_folder: Path, stem: str) -> str:
    metadata_candidates = [
        artifact_folder / f"{stem}.metadata.json",
        artifact_folder / f"{stem}.video_info.json",
    ]
    for candidate in metadata_candidates:
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            for key in ("filename", "file_name", "source_video", "video_filename", "title"):
                value = clean_text(payload.get(key))
                if value:
                    return value
    return stem


def generate_obsidian_markdown_note(
    raw_filename: str,
    data: dict[str, Any],
    transcript: str,
    ocr: str,
    image_crops: list[str],
    artifact_folder: Path,
    stem: str,
    cards_dir: Path | None,
) -> str:
    q = lambda text: str(text).replace(chr(34), chr(39))
    title = clean_text(data.get("title")) or "Untitled Video Analysis"
    category = clean_text(data.get("category")) or "Other"
    note_format = clean_text(data.get("format")) or "Other"
    category_review = bool(data.get("category_review", False))
    tags = [re.sub(r"[^A-Za-z0-9_-]", "", t.replace(" ", "_").lstrip("#")) for t in unique_nonempty(data.get("tags", []))]
    tags = [t for t in tags if t][:6]
    takeaways = unique_nonempty(data.get("key_takeaways", []))
    timeline = [format_timeline_item(item) for item in ensure_list(data.get("claim_timeline"))]
    timeline = [item for item in timeline if item]
    people = unique_nonempty(filter_valid_person_link(item) for item in ensure_list(data.get("people_mentioned")))
    locations = unique_nonempty(wrap_wikilink(item) for item in ensure_list(data.get("locations_mentioned")))
    media_titles = unique_nonempty(wrap_wikilink(item) for item in ensure_list(data.get("media_titles")))
    tools = unique_nonempty(wrap_wikilink(item) for item in ensure_list(data.get("tools_and_software")))
    dates = unique_nonempty(format_date_wikilink(item) for item in ensure_list(data.get("dates_mentioned")))
    websites = unique_nonempty(data.get("websites_and_urls", []))
    resources = normalize_resources(data.get("further_exploration", {}))

    bad_ocr = bool(data.get("flag_bad_ocr_data", False))
    no_transcript = bool(data.get("flag_no_transcript", False))
    lyrics_only = bool(data.get("flag_lyrics_only", False))
    quality_issues = unique_nonempty(data.get("data_quality_issues", []))
    yaml_tags = "\n".join(f"  - {t}" for t in tags) or "  - uncategorized"
    inline_tags = " ".join(f"#{t}" for t in tags) or "#uncategorized"
    artifacts_path = str(artifact_folder.resolve()).replace("\\", "/")

    lines = [
        "---",
        f'title: "{q(title)}"',
        f'source_video: "{q(raw_filename)}"',
        f'stem: "{q(stem)}"',
        f'artifacts_dir: "{q(artifacts_path)}"',
        f'category: "{q(category)}"',
        f'format: "{q(note_format)}"',
        f"category_review: {str(category_review).lower()}",
        f"created: {time.strftime('%Y-%m-%d')}",
        "tags:", yaml_tags,
        f"flag_bad_ocr: {str(bad_ocr).lower()}",
        f"flag_no_transcript: {str(no_transcript).lower()}",
        f"flag_lyrics_only: {str(lyrics_only).lower()}",
        "---", "", f"# {title}", "",
    ]

    summary = clean_text(data.get("summary")) or "No executive summary was returned by the synthesis model."
    lines.append("> [!abstract] Summary")
    lines.extend(f"> {part}" if part.strip() else ">" for part in summary.splitlines() or [summary])
    lines.extend(["", f"**Category:** [[{category}]] | **Format:** {note_format}", f"**Tags:** {inline_tags}"])

    if bad_ocr or no_transcript or lyrics_only or quality_issues or category_review:
        lines.extend(["", "> [!warning] Quality flags"])
        if no_transcript:
            lines.append("> - **No spoken transcript:** little or no usable speech.")
        if lyrics_only:
            lines.append("> - **Lyrics only:** audio looks like lyrics or music, not explanation.")
        if bad_ocr:
            lines.append("> - **OCR degraded:** on-screen text may be corrupt or illegible.")
        if category_review:
            lines.append("> - **Category review:** the model gave an off-list category or format; check it.")
        lines.extend(f"> - **Note:** {issue}" for issue in quality_issues)

    if takeaways:
        lines.extend(["", "## Key Takeaways"])
        lines.extend(f"- {item}" for item in takeaways)

    if timeline:
        lines.extend(["", "## Key Claims & Timeline"])
        lines.extend(f"- {item}" for item in timeline)

    entity_rows = [
        ("Tools, plugins & software", tools),
        ("Media titles", media_titles),
        ("Locations & venues", locations),
        ("Dates & milestones", dates),
    ]
    if people or any(entries for _, entries in entity_rows):
        lines.extend(["", "## Entities & Links"])
        if people:
            lines.append(f"- **People:** {', '.join(people)}")
        for label, entries in entity_rows:
            if entries:
                lines.append(f"- **{label}:** {', '.join(entries)}")

    if resources or websites:
        lines.extend(["", "## Resources & Links"])
        for group, entries in resources.items():
            lines.extend(["", f"### {group}"])
            lines.extend(format_resource(item) for item in entries)
        if websites:
            lines.extend(["", "### Websites & domains mentioned"])
            lines.extend(format_resource(site) for site in websites)

    if image_crops:
        shown = image_crops[:10]
        lines.extend(["", "## Visual Media", f"> *{len(image_crops)} still image(s) archived; showing {len(shown)}.*", ""])
        for i in range(0, len(shown), 3):
            lines.append(" ".join(f"![[{image}|250]]" for image in shown[i:i + 3]))
            lines.append("")
        lines.pop()

    lines.extend(build_artifact_section(artifact_folder, stem, cards_dir))

    transcript_log = transcript.replace("\n", "\n> ")
    ocr_log = ocr.replace("\n", "\n> ")
    lines.extend([
        "", "## Human Analysis & Revisit Notes",
        "> *Personal insights, follow-up research, timestamp references, and project ideas:*",
        "", "---", "",
        "> [!NOTE]- Source Data Logs (Spoken Audio & Florence-2 OCR)", ">",
        "> ### Spoken Audio Transcript", "> ```text", f"> {transcript_log}", "> ```", ">",
        "> ### On-Screen Florence-2 OCR Headlines", "> ```text", f"> {ocr_log}", "> ```", "",
    ])
    return "\n".join(lines)


def build_prompt(transcript: str, ocr: str, analysis: str, taxonomy: str) -> str:
    return f"""You are an advanced knowledge-graph protocol for an Obsidian vault. Synthesize only the supplied evidence. Do not invent facts, names, links, resources, timestamps, or claims.

Rules:
1. Give a descriptive 4–10 word title; ignore raw filenames.
2. The executive summary must contain 5–7 complete sentences and distinguish evidence from uncertainty.
3. Do not return creator/author information in any field. The final note must not create a creator graph link.
4. In people_mentioned, include only full names (first and last names) or established public aliases. Never include casual standalone first names.
5. Extract specific software, DAWs, plugins, instruments, hardware, media titles, dates, locations, and explicit domains/URLs only when supported by the source material.
6. Further exploration must be grouped resources that are explicitly named or directly relevant to claims in the supplied evidence. Use empty arrays when none are justified.
7. Produce 2–4 timestamped claims only when transcript timestamps actually support them.
8. Set quality flags honestly. All three inputs below were found in an artifact folder.
9. "category" is the TOPIC the video is about and "format" is HOW it is presented. Copy each EXACTLY from the allowed lists below. Never invent a new value. Choose the most specific topic that fits; use "Other" only as a last resort.
10. "tutorial" only if the video teaches steps to complete a task. A list of websites, apps or tools is a "Resource roundup". A set of short techniques is "Tips & tricks".
11. "category_reason" is one short sentence naming the evidence for both choices.
13. TONE CHECK: first decide whether the speaker is sincere or joking. If the video is comedy, satire, sarcasm or a performed bit, set format to "Entertainment or comedy", set category to "Comedy & memes", and write the summary so it says the claims are jokes or satire and are not presented as the speaker's sincere view. Put the real subject (for example a medical condition) in tags.
12. "tags" are 3-6 short lowercase tags about the main subject taught or discussed. Ignore hook, intro, background or unrelated footage (for example a clip of a motorcycle used only to grab attention is NOT a topic). Base tags on the spoken content and the educational on-screen text.

{taxonomy}

=== SPOKEN AUDIO TRANSCRIPT ===
{transcript}

=== ON-SCREEN HEADLINES (FLORENCE OCR) ===
{ocr}

=== PRELIMINARY VISUAL CONTEXT ===
{analysis}

Return valid JSON only with exactly these keys:
{{
  "title": "",
  "summary": "",
  "key_takeaways": [],
  "further_exploration": {{
    "media": [],
    "websites_and_documentation": [],
    "tools_and_downloads": [],
    "related_topics": []
  }},
  "websites_and_urls": [],
  "category": "",
  "format": "",
  "category_reason": "",
  "tags": [],
  "people_mentioned": [],
  "locations_mentioned": [],
  "media_titles": [],
  "tools_and_software": [],
  "dates_mentioned": [],
  "claim_timeline": [],
  "flag_no_transcript": false,
  "flag_lyrics_only": false,
  "flag_bad_ocr_data": false,
  "data_quality_issues": []
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: recursive artifact-to-Obsidian synthesis worker")
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        help="Optional video file path(s). If omitted, synthesize every complete artifact folder.",
    )
    args = parser.parse_args()

    cfg = load_config()
    paths_cfg = cfg.get("paths", {})
    synth_cfg = cfg.get("models", {}).get("qwen_synthesis", {})
    artifacts_root = Path(paths_cfg.get("artifacts_dir", "artifacts"))
    artifacts_dir = artifacts_root if artifacts_root.is_absolute() else BASE_DIR / artifacts_root
    topics, formats = load_taxonomy(BASE_DIR / paths_cfg.get("categories_file", "categories.txt"))
    taxonomy_text = taxonomy_prompt_block(topics, formats)
    catalog_root = Path(paths_cfg.get("vault_catalog_dir", "vault_catalog"))
    catalog_dir = catalog_root if catalog_root.is_absolute() else BASE_DIR / catalog_root
    catalog_dir.mkdir(parents=True, exist_ok=True)

    if args.video:
        jobs, missing_targets = find_jobs_for_targets(artifacts_dir, args.video)
        print(f"[Stage 4] Targeted mode: {len(args.video)} supplied target video(s).")
        for filename in missing_targets:
            print(f"[SKIP] {filename}: no complete artifact triplet found under {artifacts_dir}")
    else:
        jobs = scan_complete_artifacts(artifacts_dir)
        print("[Stage 4] Scan-all mode: no --video targets supplied.")
        print(f"[Stage 4] Recursively scanning artifact folders under: {artifacts_dir}")

    if not jobs:
        print("[Stage 4] No complete artifact triplets found. Stage 4 completed without generating notes.")
        return

    model_id = synth_cfg.get("model_id", "Qwen/Qwen2.5-14B-Instruct")
    max_new_tokens = int(synth_cfg.get("max_new_tokens", 1800))
    attn_impl = synth_cfg.get("attn_implementation", "sdpa")
    print("=" * 65)
    print("[Stage 4 Worker] Recursive Artifact-Validated Obsidian Synthesizer (v5.1 tone)")
    print(f"Model: {model_id} (4-bit NF4)")
    print(f"Complete artifact folders queued: {len(jobs)}")
    print(f"Vault output: {catalog_dir}")
    print("=" * 65)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    print(f"\n--> Loading {model_id} onto GPU...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    ).eval()

    for index, (stem, artifact_folder, paths) in enumerate(jobs, start=1):
        transcript_path, ocr_path, analysis_path = paths
        transcript = transcript_path.read_text(encoding="utf-8", errors="ignore").strip()
        ocr = ocr_path.read_text(encoding="utf-8", errors="ignore").strip()
        analysis = analysis_path.read_text(encoding="utf-8", errors="ignore").strip()
        raw_filename = source_video_name(artifact_folder, stem)
        image_crops = load_image_crops(artifact_folder, stem)
        cards_dir = catalog_dir / "attachments" / stem

        print(f"\n[{index}/{len(jobs)}] Synthesizing artifact folder: {artifact_folder}")
        messages = [
            {"role": "system", "content": "You are a precise technical synthesis protocol. Output valid JSON only."},
            {"role": "user", "content": build_prompt(transcript, ocr, analysis, taxonomy_text)},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        completion = generated[0][inputs.input_ids.shape[1]:]
        response = tokenizer.decode(completion, skip_special_tokens=True)
        del inputs, generated, completion
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        final_data = clean_json_response(response)
        original_category, original_format = final_data.get("category"), final_data.get("format")
        final_data["category"], topic_ok = resolve_choice(original_category, topics, TOPIC_ALIASES, "Other")
        final_data["format"], format_ok = resolve_choice(original_format, formats, FORMAT_ALIASES, "Other")
        final_data["category_review"] = not (topic_ok and format_ok)
        if final_data["category_review"]:
            final_data["category_model_raw"] = {"category": original_category, "format": original_format}
            print(f" [Category review] model said category={original_category!r} format={original_format!r}; stored as {final_data['category']!r} / {final_data['format']!r}")
        final_data.pop("author", None)
        final_data.pop("creator", None)
        final_data.setdefault("title", stem.replace("_", " ").title())
        final_data.setdefault("summary", "No executive summary was returned by the synthesis model.")

        final_json_path = artifact_folder / f"{stem}.final.json"
        final_json_path.write_text(json.dumps(final_data, indent=2, ensure_ascii=False), encoding="utf-8")
        note_text = generate_obsidian_markdown_note(
            raw_filename, final_data, transcript, ocr, image_crops,
            artifact_folder, stem, cards_dir,
        )
        existing = find_existing_note(catalog_dir, stem, raw_filename)
        if existing is not None:
            note_path = existing
            old_text = existing.read_text(encoding="utf-8", errors="ignore")
            backup = backup_note(existing, BASE_DIR / "_backups" / "notes")
            note_text = carry_over_human_section(note_text, old_text)
            print(f" [Existing note] updating in place: {existing.name} (backup: {backup.name})")
        else:
            note_path = catalog_dir / f"{sanitize_filename(final_data['title'])}.md"
        note_path.write_text(note_text, encoding="utf-8")
        print(f" [Vault Note Saved] -> {note_path.name}")
        print(f" [Artifact JSON] -> {final_json_path}")

    print("\nStage 4 Obsidian synthesis worker completed successfully.")


if __name__ == "__main__":
    main()
