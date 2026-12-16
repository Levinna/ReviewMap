# Run a new ReviewMap experiment

Run the commands from the repository root with Python 3.10 or newer. Choose one corpus and keep the same shell open. `$prompts` points to its prompts and `$run` to one model’s results.

[500 study papers](#500-study-papers) · [12 development papers](#try-12-development-papers) · [ICLR 2024](#iclr-2024) · [Your own reviews](#your-own-journal-or-venue)

To start offline, [compare the saved development labels](#compare-annotations). To recalculate the published results, see the [study reproduction guide](docs/STUDY_REPRODUCTION.md).

## Prepare the corpus

### 500 study papers

Start without reviewer scores and confidence. This command reuses the [README prompts](README.md#start-a-new-experiment-on-the-500-papers) if you already built them.

```bash
prompts=local_runs/without-headers
if [ ! -f "$prompts/run_settings.json" ]; then
  python3 scripts/build_prompts.py --study-500 --headers remove --prompts-dir "$prompts"
fi
```

For a [header comparison](#compare-header-conditions), finish annotating the first set, then repeat with headers on the same 17,654 comments.

```bash
prompts=local_runs/with-headers
if [ ! -f "$prompts/run_settings.json" ]; then
  python3 scripts/build_prompts.py --study-500 --headers include --prompts-dir "$prompts"
fi
```

`include` adds available scores and confidence to the reviewer headings. Both settings preserve any scores in the review text.

### Try 12 development papers

[Five readers](Data/dev/validation/) independently coded all 470 comments with reviewer scores and confidence visible.

```bash
prompts=local_runs/dev
python3 scripts/build_prompts.py --data-dir Data/dev/corpus --headers include --prompts-dir "$prompts"
```

## Use another corpus

### ICLR 2024

This command downloads the first 500 papers with codable comments in snapshot order (1,932 reviews, 19,065 segments).

```bash
prompts=local_runs/iclr2024
python3 scripts/iclr_corpus.py collect --snapshot --year 2024 --reviewed-papers 500 \
  --output local_corpus/iclr
python3 scripts/build_prompts.py --data-dir local_corpus/iclr/2024 --headers remove --prompts-dir "$prompts"
```

See [ICLR coverage and parsing rules](docs/ICLR_YEARS.md) for other editions and selection options.

### Your own journal or venue

Try the [fictional journal review](examples/review_sections.jsonl) offline. It has two comments. For your own data, replace the input file and choose fresh corpus and prompt directories.

```bash
prompts=local_runs/journal
python3 scripts/corpus_adapter.py --input examples/review_sections.jsonl --output local_corpus/journal
python3 scripts/build_prompts.py --data-dir local_corpus/journal --headers remove \
  --prompts-dir "$prompts" --human-dir "$prompts/materials" --human-level act
```

Supply one JSON object per paper, one per line.

- Include `paper_id`, `title`, `abstract` and a list of `reviews`. Use a filename-safe ID such as `journal-001` and keep its mapping to the DOI separately. Paper `keywords` are optional.
- Give each review a unique `reviewer_id` pseudonym within the paper and a `sections` object mapping names to text. Optional `score` and `confidence` values are numeric.

The adapter splits paragraphs and list items, preserves custom section names and records source text and offsets. In a free-text `Review`, the `review-sections-v2` parser recognizes combined headings such as `Strengths and Weaknesses:`. It keeps `Paper Summary` spans in the raw review and excludes them from coding.

Already segmented? Pass the directory containing `papers.jsonl`, `reviews_metadata.jsonl` and `segmented_comments.jsonl` directly to `--data-dir`. See the [schema](Data/SCHEMA.md).

## Check your selection

Before sending any requests, check the source, header setting and number of prompts. Expect **one prompt** for the journal example, **12** for development or **500** for either full batch.

```bash
cat "$prompts/run_settings.json"
```

- `run_settings.json` records input hashes, header availability and `model_instruction_profile`. The original study inputs use the archived `study` instructions. New corpora use `guideline-grounding-v1`, which asks the model to cite evidence for each CAL judgment it marks as grounded.
- `manifest.json` lists one `paper_<id>.json` per paper with codable comments, including those under custom headings.
- Check `segmented_comments.jsonl` against the source. Across conditions, each `(paper_id, reviewer_id, comment_id)` should refer to the same text and section.

Choose [a model endpoint](#annotate-with-a-local-or-hosted-model) or [a chat interface](#annotate-in-a-chat-interface). Both produce labels you can [compare](#compare-annotations) or [combine into a panel](#aggregate-a-three-model-panel).

## Annotate with a local or hosted model

The batch client sends **every paper in `$prompts` sequentially**, one paper per request. Set the Chat Completions base URL and model identifier for your server. Choose a context window and output budget that fit the longest prompt and its coding table.

```bash
run="$prompts/models/qwen/run_1"
python3 scripts/annotate_corpus.py --prompts "$prompts" --output "$run" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-7B-Instruct \
  --temperature 0.6 --max-tokens 16000 --retry-format
```

For authentication, pass the environment variable name with `--api-key-env`. To change the default token field from `max_tokens`, add `--token-parameter max_completion_tokens`. Replace `--temperature 0.6` with `--omit-temperature` to leave that field out.

For a different API, [export the messages](#annotate-in-a-chat-interface), send them through the provider's SDK and import the Markdown replies. See [chat and model options](docs/CHAT_AND_MODELS.md).

A complete run writes `$run/all_codings.jsonl`. Check `$run/corpus_status.json` for coverage, attempts, repairs and truncated replies.

- `--retry-format` allows one format correction. Repeat the command to resume an interrupted run. Choose a fresh run directory for a new model, settings or repetition.
- Add `--save-partial` to continue past malformed or truncated replies. An incomplete run saves verified papers in `partial_codings.jsonl`. Rerun to retry missing papers. Endpoint errors stop new requests.
- To recover verified papers offline, repeat the same run arguments with `--save-partial cached-only`.

## Annotate in a chat interface

Export one packet per paper in the selected batch. Use a fresh packet directory for each set of replies.

```bash
python3 scripts/chat_corpus.py export --prompts "$prompts" --output "$prompts/packets"
```

1. Start a new conversation per paper. Paste its `combined.txt` as one message. For separate roles, use `system.txt` and `user.txt` and import with `--roles separate`.
2. Save each complete Markdown reply as `$prompts/packets/replies/paper_<id>.md`, for example `paper_journal-demo.md`. Keep `packet_id.txt` in that folder.
3. Record the date and displayed model version. Replace the model name below and import the full set.

```bash
run="$prompts/models/chat/run_1"
python3 scripts/chat_corpus.py import --packets "$prompts/packets" \
  --replies "$prompts/packets/replies" --model "model shown in the interface" \
  --roles combined --output "$run"
```

The importer checks the packets and comment IDs, then writes `$run/all_codings.jsonl`. For a rejected reply, check `$run/corpus_run.json` and use a fresh output directory for the next import. The [single-paper chat workflow](docs/CHAT_AND_MODELS.md) records individual format corrections.

## Compare annotations

### Try the saved development labels offline

Compare the open-weight panel with the five-reader reference in the same file. Expect 423 matches out of 470 and Cohen’s κ of .633.

```bash
python3 scripts/validate_annotations.py compare --comments Data/dev/corpus/segmented_comments.jsonl \
  --reference Data/dev/validation/labels.jsonl --predictions Data/dev/validation/labels.jsonl \
  --saved-panel "Open-weight panel" --output local_runs/published-open-vs-human.json
```

For your own **12-paper development run**, use the `$prompts` and `$run` set above. The same command works for batch and chat results.

```bash
python3 scripts/validate_annotations.py compare --comments "$prompts/segmented_comments.jsonl" \
  --reference Data/dev/validation/labels.jsonl --predictions "$run/all_codings.jsonl" \
  --output "$run/vs-human.json"
```

### Compare with new readers

The journal example prepares act-only reading sheets in `$prompts/materials`. For another source, add `--human-dir "$prompts/materials" --human-level act` when building prompts. Create a separate TSV for each reader.

```bash
for reader in reader1 reader2 reader3; do
  python3 scripts/validate_annotations.py template --comments "$prompts/segmented_comments.jsonl" \
    --raters "$reader" --output "$prompts/$reader.tsv"
done
```

Give each reader their TSV, the per-paper sheets and the [annotation guideline](Data/guidelines/annotation_guideline.md). Ask them to enter ASM, CAL or FLAG independently in their column, such as `rater:reader1`. Compare the completed sheets with the journal run.

```bash
python3 scripts/validate_annotations.py compare --comments "$prompts/segmented_comments.jsonl" \
  --reference "$prompts/reader1.tsv" "$prompts/reader2.tsv" "$prompts/reader3.tsv" \
  --predictions "$run/all_codings.jsonl" --output "$run/vs-human.json"
```

### Compare header conditions

Run the same 500 papers with and without score and confidence headers. Keep the checkpoint, sampling settings, output budget and retry policy fixed. This example compares the first Qwen run in each condition.

```bash
python3 scripts/validate_annotations.py compare \
  --comments local_runs/with-headers/segmented_comments.jsonl \
  --reference local_runs/with-headers/models/qwen/run_1/all_codings.jsonl \
  --predictions local_runs/without-headers/models/qwen/run_1/all_codings.jsonl \
  --output local_runs/qwen-header-comparison.json
```

To measure variation across runs, compare `run_1` and `run_2` in the same condition. Give each report a new filename.

### Read a comparison

The report compares Level 1 labels. For human annotations, it uses the most frequent code and breaks ties in ASM, CAL, FLAG order. `reference.tied_modes` counts those ties.

- `coverage` counts matched comments. Complete coverage is the default. For partial results, pass `partial_codings.jsonl` with `--allow-partial` and report the matched count.
- `comparison` gives raw agreement, Cohen’s κ and CAL precision and recall. The confusion matrix uses reference labels as rows and predictions as columns.
- Section comparisons use paired comments. Zero-CAL rates count only reviews with complete labels from all required readers on both sides.
- To compare sections at similar comment lengths, examine CAL shares within word-count bands. The [study analysis](scripts/analysis/corpus_metrics.py) weights Strengths and Weaknesses by the same pooled length distribution.

The comparison checks recorded text and sections against the inventory when available. For older files matched by ID alone, keep the original segments.

## Aggregate a three-model panel

For each of three models, collect three independent responses to the same prompts. Store complete runs under `$prompts/models/<alias>/run_1`, `run_2` and `run_3`. Replace the aliases and paths below with your own.

```bash
python3 scripts/aggregate_v2.py --comments "$prompts/segmented_comments.jsonl" \
  --condition "${prompts##*/}" --model qwen "$prompts/models/qwen" \
  --model gemma "$prompts/models/gemma" --model third "$prompts/models/third" \
  --output "$prompts/panel"
```

Each model votes across its runs, then the panel votes across models. Act ties follow run order, then `--model` order. At each stage, an attribute needs two matching yes/no votes from voters who chose the winning act.

Use `$prompts/panel/final_consensus.jsonl` as `--predictions` in a comparison. Read `$prompts/panel/summary.json` for section rates, agreement, vote tiers and attribute coverage.

Use a separate directory for every run. The aggregator checks for reused files and verifies recorded hashes for prompts, segments and labels. For inputs split across directories, use the [configuration format](docs/CHAT_AND_MODELS.md#combine-single-paper-runs-into-a-panel).

## Inspect a new panel

After aggregating the [journal example](#your-own-journal-or-venue), use the same comments and panel directory to build the [three role views](README.md#one-comment-three-roles). For another corpus, replace `journal-demo` with a paper ID from the selected batch.

```bash
python3 scripts/role_views.py journal-demo --comments "$prompts/segmented_comments.jsonl" \
  --panel "$prompts/panel" --output "$prompts/discussion.html"
```

Open the HTML file locally. The command checks the source comments against the panel manifest and rebuilds the consensus from the three votes. Custom panels take one comments file and show the paper ID with scores blank.

In **Area chair**, choose **Link an author reply** under a comment. Compare linked replies in **Discussion**. Use **Save notes** before closing the page to export your decisions separately from the panel labels. The HTML includes review text and votes. Share it only with authorized readers.

## Python entry points

- `scripts.iclr_source.iter_forums` and `scripts.iclr_parse.normalize_forum` read a public ICLR source and normalize one paper at a time.
- `scripts.build_prompts.prepare_prompts` prepares one corpus and header condition. `scripts.validate_annotations.compare` scores keyed annotation files.
- `scripts.corpus_adapter.normalize_sections` converts one paper into paper metadata, review metadata, raw reviews and segments. `write_corpus` accepts an iterable of these tuples.

This notebook cell reads the [journal example](examples/review_sections.jsonl) and writes a directory for `build_prompts.py --data-dir`.

```python
import json
from pathlib import Path
from scripts.corpus_adapter import normalize_sections, write_corpus

with Path("examples/review_sections.jsonl").open(encoding="utf-8") as source:
    papers = (normalize_sections(json.loads(line)) for line in source if line.strip())
    write_corpus("local_corpus/journal-python", papers, provenance={"source": "example journal"})
```

## Publishing a fork

Cite the [ReviewMap study](https://arxiv.org/abs/2611.07489), record the starting commit and describe any changes to the corpus, parser or instructions. See the [license guide](LICENSE.md) for terms by material.
