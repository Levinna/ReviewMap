# Reproducing the ICLR 2026 study

[Reproduce the results](../README.md#reproduce-the-results) offline with Python 3.10 or newer. Run the commands below from the repository root to inspect individual steps or generate new annotations.

## Files produced by the CPU run

Paths are relative to the output directory passed to `reproduce.py`.

| Path | Contents |
| --- | --- |
| `results.json` | Segmentation checks, comparisons to the archived results, human–model agreement, and the score/confidence-header comparison |
| `main/`, `headers_removed/` | Recomputed panel and per-model labels, vote support, attribute coverage, and counts of missing, duplicate, or unexpected rows |
| `dev/diagnostics.json` | Development-set results by section and vote support, including panel agreement and CAL precision when each human annotator is left out |
| `corpus_metrics.json` | Counts by act and primary area, CAL rates by section and comment length, and dependence of the author response menu on act and attributes |
| `header_sensitivity.json` | Changes in final labels and review-level CAL counts across input conditions, variation across runs within each condition, and comparisons on matched items |

### Reproduce human–model agreement only

Compare the saved panel votes with the five annotators’ act labels on 470 development comments. Choose a new output file.

```bash
python3 scripts/analysis/dev_validation.py --labels Data/dev/validation/labels.jsonl --output ../reviewmap-dev-validation.json
```

## Study inputs

Each [study prompt](../Data/prompts/) covers one paper. The system message includes the [annotation guideline](../Data/guidelines/annotation_guideline.md). The user message supplies the title, abstract, keywords and segmented review comments, grouped by reviewer pseudonym with score and confidence. Models quote two to four claims from the abstract before coding each comment by ID and section.

The prompts exclude the full paper, the separate soundness rating and the acceptance decision. All five [human annotators](../Data/dev/validation/protocol.json) saw scores and confidence. The comparison uses their Level 1 act labels.

The [second set of prompts](../Data/sensitivity/prompts/) omits both headers on the same 500 papers. Scores mentioned in review text remain visible. Each condition uses three runs per model across both corpus partitions. Retries count toward the original run.

With `--data-dir`, the builder uses [file hashes](../Data/PROVENANCE.json) to recognize study inputs. Unchanged segments keep the study order. Edited segments use file order. Changes to the input files or guideline select the instructions for new experiments. Use `--guideline path/to/your.md` to keep the original intact. Check `comment_order` and `model_instruction_profile` in `run_settings.json`.

## Collection, sampling, and segmentation

The [corpus manifest](../Data/corpus_manifest.json) lists paper IDs and preprocessing profiles for each partition.

To check the first 150 papers offline, run the parser on the saved reviews.

```bash
python3 scripts/segment_reviews.py --raw-reviews Data/main/corpus/main/raw_reviews.jsonl --profile main --output ../reviewmap-main-segments.jsonl --compare Data/main/corpus/main/segmented_comments.jsonl
```

The CPU run checks all three profiles. When a section contains a list, the profiles differ in how they handle text before the first selected marker.

| Profile | Input directory | Papers | Comments | Text before the marker |
| --- | --- | ---: | ---: | --- |
| `main` | `Data/main/corpus/main/` | 150 | 5,336 | Apply the usual filters |
| `batch2` | `Data/main/corpus/batch2/` | 350 | 12,318 | Discard |
| `dev` | `Data/dev/corpus/` | 12 | 470 | Apply the usual filters |

The analyses use the saved segments. See `segmentation` in `results.json` for counts under the alternative profile.

### Collect the same paper IDs today

Set `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD` in your shell for the [OpenReview client](https://docs.openreview.net/getting-started/using-the-api/installing-and-instantiating-the-python-client). The collector saves only publicly readable papers and official reviews.

```bash
python3 -m pip install -r scripts/requirements-collection.txt
python3 scripts/collect_openreview.py --authenticate --papers Data/main/corpus/main/papers.jsonl --output ../reviewmap-current-main
```

For the other partitions, use the corresponding `papers.jsonl` and `--profile batch2` or `--profile dev`. Choose a new output directory each time. The development profile has no minimum review count.

### Draw a new sample

Use the manifest for the study sample. The original API population and ordering are unavailable, so seed 42 alone cannot recover the same IDs. These commands save a new pool in API order and draw two disjoint samples.

```bash
python3 scripts/collect_openreview.py --authenticate --population --output ../reviewmap-current-population
python3 scripts/sample_corpus.py --pool ../reviewmap-current-population/pool.jsonl --profile main150 --exclude Data/dev/corpus/papers.jsonl --output ../reviewmap-new-main.jsonl
python3 scripts/sample_corpus.py --pool ../reviewmap-current-population/pool.jsonl --profile batch2 --exclude Data/dev/corpus/papers.jsonl --exclude ../reviewmap-new-main.jsonl --output ../reviewmap-new-batch2.jsonl
```

Both commands exclude the development papers. In the study, only the second sampling step explicitly excluded them. See [sampling profiles](../Data/PROVENANCE.json) for the minimum allocation per area and decision.

## Generate tables and figures

The exporter writes tables, the dashboard case and an input manifest using the standard library. For Figure 3, install matplotlib and add `--plots`.

```bash
python3 -m pip install -r scripts/requirements-figures.txt
python3 scripts/render_release_assets.py --bundle . --output ../reviewmap-assets --plots
```

To generate Figure 3 alone, use the plotting script.

```bash
python3 scripts/plot_attribute_agreement.py --summary Data/main/aggregation/summary.json --output-dir ../reviewmap-figure3
```

Use a new output directory for each command. The figure was rendered with Python 3.12.3, matplotlib 3.10.8, and NumPy 2.1.0.

## Fresh inference with the study panel

The commands below are reference configurations for GPU inference. We have not tested them end to end on all three checkpoints. For the published numbers, use the saved outputs.

Use the 12 development papers to inspect the prompts before starting inference.

```bash
python3 scripts/build_prompts.py --data-dir Data/dev/corpus --guideline Data/guidelines/annotation_guideline.md --prompts-dir ../reviewmap-dev-prompts
```

The study used BF16 without quantization, temperature 0.6 and up to three attempts per paper. The server supplied top-p and top-k. Output limits are in tokens.

| Model | Checkpoint | With headers | Without headers | Server top-p / top-k |
|---|---|---:|---:|---|
| Qwen | `Qwen/Qwen3.5-27B` | 16,000 | 16,000 | 0.95 / 20 |
| Nemotron | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | 20,000 | 16,000 | 0.95 / no model-specific override |
| Gemma | `google/gemma-4-31b-it` | 4,000 | 16,000 | 0.95 / 64 |

For some papers we retried the main request with a limit of 14,000 or 20,000 tokens. The [generation record](../Data/PROVENANCE.json) gives retry counts from the available main logs and lists software versions and server seeds for the runs without headers.

Start one vLLM server in a separate terminal. Adjust GPU IDs and tensor parallelism for your hardware. For example, 120 billion BF16 parameters take about 240 GB for weights alone, before the KV cache and runtime overhead.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3.5-27B --served-model-name qwen-3.5-27b --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 30000 --max-num-seqs 256 --dtype bfloat16 --port 8001 --host 127.0.0.1
CUDA_VISIBLE_DEVICES=0,1 vllm serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 --served-model-name nemotron-3-super --tensor-parallel-size 2 --gpu-memory-utilization 0.90 --max-model-len 30000 --max-num-seqs 256 --dtype bfloat16 --port 8002 --host 127.0.0.1
CUDA_VISIBLE_DEVICES=0 vllm serve google/gemma-4-31b-it --served-model-name gemma-4-31b-it --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 30000 --max-num-seqs 256 --dtype bfloat16 --port 8003 --host 127.0.0.1
```

Build either prompt set or both.

```bash
python3 scripts/build_prompts.py --study-500 --headers include --prompts-dir local_runs/with-headers
python3 scripts/build_prompts.py --study-500 --headers remove --prompts-dir local_runs/without-headers
```

Each command reproduces the 500 saved prompts for its condition. In the [batch client](../EXTENDING.md#annotate-with-a-local-or-hosted-model), use the port and model alias from your server command. If you use the original [annotation client](../scripts/run_annotation.py), install its dependencies with `python3 -m pip install -r scripts/requirements-inference.txt`.

[Compare header conditions](../EXTENDING.md#compare-header-conditions)
