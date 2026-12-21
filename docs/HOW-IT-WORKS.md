# How it works

## The big picture

`run.py` reads your videos in place and launches four worker scripts in order. Each worker handles every pending video in one process, so a model is loaded once per stage rather than once per video. After each stage the runner checks every expected output file; a video that fails is dropped from later stages while the rest continue.

```text
videos/clip.mp4
   |
   +--> Stage 1  faster-whisper      -> artifacts/clip/clip.transcript.txt
   +--> Stage 2  Florence-2          -> artifacts/clip/clip.florence_ocr.txt  (+ stills, review files)
   +--> Stage 3  Qwen2.5-VL          -> artifacts/clip/clip.analysis.json
   +--> Stage 4  Qwen2.5-14B (4-bit) -> artifacts/clip/clip.final.json  +  Descriptive Title.md
```

## Stage 1: transcription

- Uses faster-whisper (`large-v3` by default) on the GPU with voice-activity detection.
- Writes a timestamped transcript (`MM:SS.cc - MM:SS.cc text`) and a plain-text version.
- Prints the detected language and its confidence.
- If there is no speech, it writes "No audible speech detected" so later stages still run.

## Stage 2: OCR and still images

Stage 2 is the most elaborate stage because its job is **spelling authority**. Whisper writes names phonetically; on-screen text is the only place a name is spelled letter by letter. Stage 4 turns names into wikilinks, so one wrong letter would create a wrong graph node.

**Pass 1** samples frames every `sample_interval_sec` and runs Florence-2 OCR. It then:

1. Classifies each line (junk, UI chrome such as "subscribe", too small, URL, name-like text).
2. Joins vertically stacked lines into phrases.
3. Clusters time-separated variants of the same line and keeps the most complete, well-supported spelling.
4. Removes burned-in captions (judged per appearance, with a "caption band" test and, when a transcript exists, time alignment with speech). They go to `*_captions.txt`, not deleted.
5. Separates scene text (shirts, logos, signs) using tilt, movement, short ALL-CAPS, recurrence and your `scene_text_words.txt`. They go to `*_scene_text.txt`.
6. Cuts watermarks out of fused lines.
7. Verifies every non-URL line against independent evidence: your known names, the Stage 1 transcript, a word-frequency list (optional `wordfreq`), or several identical fresh reads. A line with none is marked `?`. It is never altered or dropped; a screenshot, crop and timestamp are saved for review.

A **motion gate** skips OCR on frames that are moving on both sides with no stable text edges, such as handheld footage, while still reading a title over moving footage. A heartbeat read every few seconds keeps a safety net.

**Pass 2** scans for still images (slide cards, album art, photos), picks the most visually diverse ones up to `max_images_per_video`, saves them, and OCRs each at its own resolution. Card text is merged into matching frame lines.

### Stage 2 output files

All are in `artifacts/<stem>/` unless noted.

| File | Content |
|---|---|
| `<stem>.florence_ocr.txt` | Timestamped kept lines (`?` marks unverified) |
| `<stem>.florence_ocr_text.txt` | The same without timestamps |
| `<stem>.florence_ocr_names.json` | Proper-noun candidates with every variant and its count |
| `<stem>.florence_ocr_raw.json` | All sampled lines with box, height, tilt and skipped flags |
| `<stem>.florence_ocr_cards.json` | OCR of the extracted still cards |
| `<stem>.extracted_images.json` | List of saved still images |
| `<stem>.florence_ocr_captions.txt` | Burned-in captions moved out |
| `<stem>.florence_ocr_scene_text.txt` | Scene text moved out |
| `<stem>.florence_ocr_review.txt/.json` | Lines marked `?` with suggestions and screenshots |
| `<stem>.florence_ocr_explain.txt` | Why each line was dropped, merged or moved (with `--explain`) |
| `<stem>.florence_ocr_corrections.txt` | Your fixes, applied on the next run |

Still images and review screenshots are saved under `vault_catalog/attachments/<stem>/`.

### OCR accuracy design

- **Nothing is silently deleted.** Moved lines go to their own files; uncertain lines stay in the output with a `?`.
- **Corrections are yours to make.** Put `wrong text, right text` (one per line) in the corrections file; they apply on the next run.
- **Re-run cheaply.** `python stages/02_florence_ocr.py --video clip.mp4 --from-raw --explain` re-runs only the filtering, merging and verification from the saved raw file, with no model and no Pass 2.
- Stage 2 flags: `--explain`, `--from-raw`, `--no-motion-gate`, `--keep-scene-text`, `--keep-captions`.

## Stage 3: visual analysis

Qwen2.5-VL looks at `num_keyframes` frames and produces preliminary visual context saved as `<stem>.analysis.json`. Stage 4 receives this alongside the transcript and OCR.

## Stage 4: synthesis

Qwen2.5-14B-Instruct, loaded in 4-bit (NF4), receives the transcript, OCR text and visual analysis and returns structured JSON only. The prompt tells it to use only the supplied evidence, never invent names, links or resources, and never return creator information. The script then:

- cleans the JSON (and records a `raw_output` fallback if the model returned invalid JSON),
- filters people to full names only and wraps entities in `[[wikilinks]]`,
- writes `<stem>.final.json` and the Markdown note.

A stage only runs for a video when its inputs are complete: Stage 4 needs the transcript, OCR text and analysis JSON together, and skips incomplete folders.

### Anatomy of a note

A note has YAML front matter (`title`, `source_video`, `category`, `tags`, quality flags), then: executive summary, key takeaways, further exploration (media, websites, tools, related topics), promoted domains, people of interest, interconnected entities (tools, media titles, locations, dates), a timestamped claims timeline, extracted still images, a **Human Analysis** section for your own notes, and collapsible source logs (transcript and OCR). Quality flags (`flag_no_transcript`, `flag_lyrics_only`, `flag_bad_ocr_data`) are set honestly when the evidence is weak. See the [example](EXAMPLE-NOTE.md).

## Verification and failure handling

After every worker, the runner checks each video's expected output:

| Status | Meaning |
|---|---|
| OK | Exists, non-empty, written by this run, valid JSON |
| WARN | Output exists but degraded (for example, the model reply was not valid JSON, or the final JSON lacks a title or summary) |
| SKIP | A valid output already existed, so the stage was skipped |
| FAIL | Missing, empty, stale, invalid, or the worker could not start |

A failed video is skipped in later stages; the others continue. The exit code is non-zero if anything failed or publishing was cancelled or partly failed.

## Configuration safety

Workers read `config.json` from disk, so for a run with presets or `--set` overrides the runner writes the effective config there, then restores the original afterwards. If a run is killed, the next launch notices `config.json.run-backup` and restores it automatically.

## Model update check

`model_check.py` runs at startup. It compares the commit hash of each configured model in your Hugging Face cache with the current hash on the Hub (looked up at most once per 24 hours, with a short timeout), and prints a notice only when they differ. It never downloads anything unless you pass `--update-models`. It is silent when offline or when `HF_HUB_OFFLINE=1`.

## Project layout

```text
run.py                 orchestrator and settings CLI
model_check.py         silent model update check
stages/                the four workers
categories.txt         topic and format taxonomy
config.example.json    template for your local config.json
docs/                  guides
artifacts/             per-video outputs        (created, git-ignored)
vault_catalog/         stills and notes staging (created, git-ignored)
_backups/              config and vault backups (created, git-ignored)
presets/               your saved presets
```
