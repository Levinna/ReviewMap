# Read ICLR reviews across years

Use the ICLR adapter to prepare reviews for a new experiment. To reproduce the 2026 study with its original sample and segmentation rules, use the [offline command](../README.md#reproduce-the-results). Run all examples from the repository root with Python 3.10 or newer.

## Try two comments, offline

The [README demo](../README.md#try-two-comments-offline) uses a saved reply and its original prompt. To try your own model, split the same fictional review and build a fresh prompt with the current instructions.

```bash
python3 scripts/iclr_corpus.py collect --year 2024 --all \
  --notes-file examples/iclr2024.json --output local_corpus/demo
python3 scripts/build_prompts.py --data-dir local_corpus/demo/2024 \
  --guideline Data/guidelines/annotation_guideline.md --prompts-dir local_runs/demo-prompts
```

### Try your own model on the demo

Export the two-comment prompt for your chat interface.

```bash
python3 scripts/chat_annotation.py export --prompt local_runs/demo-prompts/paper_Demo2024.json \
  --output local_runs/demo-chat
```

Paste `local_runs/demo-chat/combined.txt` into a new chat as one message. Save the full answer as Markdown in `local_runs/demo-reply.md`. Replace the model name below with the identifier displayed in the interface. If you used separate system and user fields, pass `--roles separate`.

```bash
python3 scripts/chat_annotation.py import --prompt local_runs/demo-prompts/paper_Demo2024.json \
  --reply local_runs/demo-reply.md --roles combined --model 'your model identifier' \
  --output local_runs/my-chat-labels
```

Check `local_runs/my-chat-labels/all_codings.jsonl` against the source in `local_corpus/demo/2024/segmented_comments.jsonl`. To compare models, use this same prompt and a new output directory for each import. For real reviews, try [one ICLR 2024 paper](CHAT_AND_MODELS.md#prepare-one-public-paper).

## Choose a source and edition

```bash
python3 scripts/iclr_corpus.py years
python3 scripts/iclr_corpus.py collect --year 2013 --through 2026 --snapshot --limit 2 --output local_corpus/history
python3 scripts/iclr_corpus.py collect --year 2014 --snapshot --all --output local_corpus/early
```

Choose one selection option per command.

| Option | What it selects per edition |
| --- | --- |
| `--limit 500` | Up to 500 eligible submissions in source order, including papers with no public reviews. |
| `--reviewed-papers 500` | The first 500 papers that yield at least one comment after segmentation. The command reports an error if fewer qualify. |
| `--forum-id ID` | One paper in a single edition by its OpenReview forum ID. |
| `--all` | All eligible submissions. |

Snapshot lookups stream the edition’s file from the beginning, even for one paper. Each year’s `collection.json` records the source URL and pinned revision. See the [snapshot documentation](https://huggingface.co/datasets/latkes/ai-research-index-iclr-openreview/blob/4c9e09931a7814d7500630ffd064b74f1c01bcf3/README.md) for coverage dates and rights.

For live records, the adapter uses the [OpenReview API](https://docs.openreview.net/getting-started/using-the-api) without signing in by default. To sign in, install the optional SDK and set `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD` in your environment.

```bash
python3 -m pip install -r scripts/requirements-collection.txt
python3 scripts/iclr_corpus.py collect --authenticate --year 2026 --limit 2 --output local_corpus/live
```

For offline input, `--notes-file` accepts a JSON array, a `{"notes": [...]}` object or JSONL. Supply reviews as embedded direct replies, separate notes or `{"note": ..., "replies": [...]}` groups. Keep IDs, invitations, readers, parent links and early reviewer roles. All sources require publicly readable notes and fields.

| Edition | What the collector can identify |
| --- | --- |
| 2013 | The conference and workshop shared an invitation. Explicit conference oral/poster decisions identify conference papers. Other decisions, including a bare rejection, give insufficient track information. |
| 2014 | The conference used its own submission invitation. In 2013 and 2014 the same review invitation also admitted signed public posts. Only direct public reviews carrying the designated anonymous-reviewer role are included. |
| 2015–2016 | The adapter has no indexed OpenReview main-conference source for these editions. A range reports each gap and continues. |
| 2017–2023 | Legacy API v1. The filter follows each era's conference submission and official-review invitations. Many of these forms contain one general review field. |
| 2024 onward | API v2 with wrapped field values and structured forms. Availability depends on which submissions and official reviews the venue has made public. |

[ICLR 2013 proceedings](https://iclr.cc/archive/2013/conference-proceedings.html) · [2013 review policy](https://iclr.cc/archive/2013/program-details/publication-model.html) · [2014 review policy](https://iclr.cc/archive/2014/old-site/call-for-papers.html) · [OpenReview venue index](https://openreview.net/group?id=ICLR.cc)

## Inspect what was parsed

Each completed year has its own directory. Retry a failed year under the same parent. To repeat a completed edition, choose a fresh parent.

| File | Contents |
| --- | --- |
| `papers.jsonl` | One row per public submission, including the number of eligible public reviews. |
| `reviews_metadata.jsonl` | Official review note ID, stable review-level pseudonym, and available numeric score/confidence. |
| `raw_reviews.jsonl` | Public review fields admitted to the parser, names of unfamiliar fields, omitted text spans, and parsing status. |
| `segmented_comments.jsonl` | One comment, section label and source location per row. `source_start` and `source_end` index Unicode characters in the matching review and field. |
| `collection.json` | Source, year, parser version, per-file counts, section counts, unknown field names, and counts of papers or reviews without codable text. |

The parser splits paragraphs and list items and keeps introductory text. Structured fields supply section names. In free text, `iclr-fields-v3` recognizes headings such as “Strengths and Weaknesses” and “Pros/Cons” as a combined section, including after a paper summary. Check `section_origin=heading` and the omitted spans in the raw review.

Annotation requires an abstract for each paper with comments. If the builder reports missing abstracts, supply the text you have permission to use or exclude those papers before building prompts.

Before comparing Strengths and Weaknesses across years, use the source offsets to check where each heading starts. A missing Weaknesses field can mean the reviewer discussed weaknesses in a general review field.

## Adapt the module

At the repository root, use `iter_forums` to select public main-track papers and their official reviews. `normalize_forum` converts each record into paper metadata, reviewer metadata, review text and comments.

```python
from scripts.iclr_source import iter_forums
from scripts.iclr_parse import normalize_forum

forum = next(iter_forums(2024, notes_file="examples/iclr2024.json"))
paper, metadata, reviews, comments = normalize_forum(2024, forum)
item = comments[0]
raw = next(r for r in reviews if r["review_id"] == item["review_id"])
assert raw["source_fields"][item["source_field"]][item["source_start"]:item["source_end"]] == item["comment_text"]
```

For a new review form, check unfamiliar fields in `collection.json`. Map text fields in `FIELDS` and assign each new section a distinct `PREFIX` in [iclr_parse.py](../scripts/iclr_parse.py). For new invitations, update the year profile and reviewer roles in [iclr_source.py](../scripts/iclr_source.py).

Test with a public review and a reply that should be excluded. Run `python3 -m unittest discover -s tests`. If comment boundaries change, version the parser and regenerate prompts and annotations for the affected segments.
