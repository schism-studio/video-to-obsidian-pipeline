# Categories

`categories.txt` is the taxonomy the pipeline uses to label each video. You can edit it freely; changes apply to the next synthesis run.

## Format

```text
[topics]
Name | one-line definition

[formats]
Name | one-line definition
```

- Lines starting with `#` are comments.
- **`[topics]`** entries describe what the video is *about*. They become `[[wikilinks]]`, so each topic grows into a hub page in your Obsidian graph.
- **`[formats]`** entries describe *what kind* of video it is (tutorial, review, news, and so on). They are plain labels.
- The text after `|` is a short definition that steers the model. Good definitions say what belongs *and* what does not.

## Why definitions matter

The model decides between categories mostly from these sentences. A few lines in the shipped file show the technique:

- `Comedy & memes` says to use it "when the speaker is performing or joking, whatever the subject of the joke". That stops a satirical rant about politics from being filed under *Politics & government*.
- `Opinion or commentary` ends with "Not for jokes, satire or comedy bits", and `Entertainment or comedy` says "Use this when the speaker is joking, even if the subject is serious". Together they separate sincere takes from performed ones.
- `Social media & platforms` ends with "Not for content that merely appears on social media", so a comedy skit posted on Instagram does not land in a platform-news category.

## Tips for your own entries

1. Write one clear sentence describing what belongs in the category.
2. Add a "Not for ..." clause where two categories are easy to confuse.
3. Keep names short and stable; they become file names and links.
4. Keep an `Other` entry in each section as the fallback.
5. Prefer fewer, well-defined topics over many overlapping ones.

The shipped file covers about 80 topics (music and audio, software and AI, media production, gaming, tech, science, history, lifestyle, culture and more) and 17 formats. Start by deleting what you will never use.
