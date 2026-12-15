# ReviewMap

ReviewMap distinguishes **two kinds of evaluative acts** in peer-review comments. **Assessment** asks whether a paper supports its claims and meets scholarly standards. **Calibration** asks how significant the contribution is and how well it fits the venue.

[Open the local app](#open-the-local-app) · [Try the three roles](#one-comment-three-roles) · [Run a new experiment](EXTENDING.md) · [Reproduce the study](#reproduce-the-results)

![ReviewMap’s area chair view compares four reviews. For “Trivial target properties,” Qwen voted assessment while Nemotron and Gemma voted calibration.](docs/reviewmap.png)

| Level 1 · Evaluative act | Two comments about novelty (§1) | Level 2 · Attributes |
| --- | --- | --- |
| **Assessment (ASM)** | “The approach was previously proposed by X et al.” | Does the comment address a specific claim (P1), a scholarly standard (P2) or both? |
| **Calibration (CAL)** | “The novelty is insufficient for this venue.” | Does the review give explicit evidence for that judgment (`grounded`)? |

The first comment challenges a claim of priority. The authors can respond by showing **what is new**. The second calls for explaining **why the advance matters**.

For a mixed comment, code the dominant act. If neither act can be assigned, use **FLAG** and skip Level 2. See the [annotation guideline](Data/guidelines/annotation_guideline.md) for examples.

**Where do models agree?** Across 17,654 comments on 500 ICLR 2026 papers, three open-weight models agreed more closely on the act (mean pairwise κ = .764) than on P1 (.577), P2 (.464) or grounding (.328). Each attribute comparison uses comments where both models selected the applicable act and gave a yes/no answer.

On the [development set](Data/dev/validation/), the panel matched the five-annotator reference on 423 of 470 comments (κ = .633). Of the 75 comments the panel labeled CAL, 42 also received CAL in the reference. The app lets reviewers, authors and area chairs inspect each vote alongside the original comment and revise the coding.

If you use ReviewMap, please cite Kihyun Na and Injung Kim, *ReviewMap: Mapping Evaluative Acts and Automation Boundaries in Peer-Review Comments* (2026). [arXiv:2611.07489](https://arxiv.org/abs/2611.07489) · [Citation metadata](CITATION.cff)

## Open the local app

Run all examples from the repository root with Python 3.10 or newer. The app opens in your browser and uses only the Python standard library.

```bash
python3 scripts/gui.py
```

| Start with | Try this |
| --- | --- |
| **Study data** | Open the [Appendix G case](#one-comment-three-roles) or find a paper by title or ID. **Run verification** reproduces the analysis from saved outputs. |
| **Another year** | Load the ICLR 2024 example (`U0P622bfUN`) from a [public snapshot](docs/ICLR_YEARS.md) online. Inspect 37 comments from four reviews. |
| **My reviews** | Paste your own reviews or select **Fill example** → **Preview comments** → **Label by hand**. Compare your grounding decision with the saved model reply under **Try two comments offline**. |

For new reviews, [connect a model or paste a chat reply](docs/CHAT_AND_MODELS.md#use-the-browser-interface). The app shows one model’s provisional labels for new inputs and three models’ votes for the study papers.

**Save labels** and **Save HTML** preserve the original coding. Use **Save notes** for your edits before leaving the paper. Keep confidential reviews local and follow your venue’s policy. Stop the app with Ctrl+C.

## Inspect one review comment

In these two Strengths comments from §3.2, one reviewer praises the support for a claim and the other praises the impact of an idea.

| Review comment | Panel vote | Attributes |
| --- | --- | --- |
| “The claims are supported with theoretical justification.” | **ASM** (3/3) | `P1 = yes`, `P2 = no` |
| “The idea is very simple but impactful.” | **CAL** (3/3) | `grounded = no` |

Each command prints the comment, nine saved run labels, three model votes and the panel result offline.

```bash
python3 scripts/inspect_comment.py 6wA4qpyyU9 Reviewer_CW52 S2
python3 scripts/inspect_comment.py ZfCCwJ4Wcs Reviewer_jvoP S2
```

In “Trivial target properties,” the reviewer questions the choice of benchmarks. Qwen read this as ASM. Nemotron and Gemma read it as CAL.

```bash
python3 scripts/inspect_comment.py v2oYZJ7Exo Reviewer_LnWH W1
```

To inspect another segment, copy the `paper_id`, `reviewer_id`, and `comment_id` from a row in either corpus file. [Initial 150 papers](Data/main/corpus/main/segmented_comments.jsonl) · [Additional 350 papers](Data/main/corpus/batch2/segmented_comments.jsonl)

## One comment, three roles

Build an offline view of the [Appendix G case](https://arxiv.org/html/2611.07489v1#A7) from saved votes.

```bash
python3 scripts/role_views.py v2oYZJ7Exo --output local_runs/discussion.html
```

Open `local_runs/discussion.html` and select **LnWH / W1**. Is the reviewer questioning which properties the paper evaluated or how well those properties demonstrate the method’s value?

| Role | What to try |
| --- | --- |
| Reviewer | Use the [reviewer guideline](Data/guidelines/practical_reviewer_guideline.md) to check the assessment first. What evidence supports calling the properties trivial? |
| Author | Inspect reply R1. The authors clarify which properties they evaluated. You can choose **CLARIFY** even though the [default CAL menu](scripts/analysis/corpus_metrics.py) offers LEVERAGE, DEFEND and CONCEDE. |
| Area chair | Compare R1 and R5 in **Discussion**. Which part of W7 does R5 address? Select **LnWH / W7** or **G88g / S2** to inspect the split grounding votes. |

We linked and interpreted the two replies by hand. In our reading, R5 addresses the performance trade-off and leaves the benchmark question open. The app shows paraphrases and links to the full OpenReview thread.

For any paper, choose **Area chair** → **Link an author reply** on a comment. Paste the reply, select its strategy and note what it resolves. Add paper-level context in **Discussion**. **Save notes** exports your work as JSON.

Use another study paper ID with a fresh output path, or [inspect a new panel](EXTENDING.md#inspect-a-new-panel).

## Start a new experiment on the 500 papers

Build one request per paper. Use `--headers include` to show reviewer scores and confidence or `--headers remove` to omit them.

```bash
python3 scripts/build_prompts.py --study-500 --headers remove --prompts-dir local_runs/without-headers
```

Set `prompts=local_runs/without-headers` and [check your selection](EXTENDING.md#check-your-selection). Then [run a model](EXTENDING.md#annotate-with-a-local-or-hosted-model) or [export to chat](EXTENDING.md#annotate-in-a-chat-interface). Use the shared comment IDs to [compare annotations](EXTENDING.md#compare-annotations).

## Try two comments offline

These commands split a fictional review, build its prompt and import a saved model reply.

```bash
python3 scripts/iclr_corpus.py collect --year 2024 --all --notes-file examples/iclr2024.json --output local_corpus/demo
python3 scripts/build_prompts.py --data-dir local_corpus/demo/2024 --guideline Data/guidelines/annotation_guideline.md --prompts-dir local_runs/demo-prompts
python3 scripts/chat_annotation.py import --prompt local_runs/demo-prompts/paper_Demo2024.json --reply examples/demo_reply.md --model Qwen3-4B-Instruct-2507 --roles separate --output local_runs/demo-labels
```

| Comment in the demo | Label in the saved reply |
| --- | --- |
| “The held-out experiment supports the reported accuracy improvement.” | **ASM** — the experiment supports a claim. |
| “The improvement is too small to change how practitioners build datasets.” | **CAL** — the reviewer judges the improvement's practical significance. |

The model marked the second comment `grounded = yes`. What evidence does the reviewer give? Compare the [grounding rule](Data/guidelines/annotation_guideline.md#7-cal-attribute) with the model’s note in `local_runs/demo-labels/all_codings.jsonl`.

[Try your own model on the demo](docs/ICLR_YEARS.md#try-your-own-model-on-the-demo) using the prompt you just built.

## Reproduce the results

Choose a new output directory.

```bash
python3 reproduce.py --output ../reviewmap-results
```

This offline CPU run rebuilds the segments, aggregates the saved model runs and checks the results. Look for `"completed": true`, 17,654 main comments and 470 development comments.

| File | What to check |
| --- | --- |
| `corpus_metrics.json` | `universe.act_counts` gives 14,203 ASM, 3,067 CAL and 384 FLAG. |
| `results.json` → `main_corpus` | The panel assigned no CAL label in 333 of 1,955 reviews (17.0%) across Strengths, Weaknesses and Questions. It labeled 34.5% of Strengths comments and 12.2% of Weaknesses comments as CAL. |
| `results.json` → `human_validation` | Agreement with the five-annotator reference was κ = .633 for the open-weight panel and .686 for the frontier panel. |
| `results.json` → `header_sensitivity` | The runs with and without score and confidence headers yielded the same act on 17,211 of 17,654 comments (97.49%). See [generation settings](docs/STUDY_REPRODUCTION.md#fresh-inference-with-the-study-panel). |

See the [study reproduction guide](docs/STUDY_REPRODUCTION.md) for sampling, figures and model settings, and the [schema](Data/SCHEMA.md) for field definitions.

## Use ReviewMap on another year's ICLR reviews

Use the forum ID from a paper’s OpenReview URL. This example downloads four reviews of *Federated Generative Learning with Foundation Models* from the ICLR 2024 snapshot and produces 37 comments.

```bash
python3 scripts/iclr_corpus.py collect --snapshot --year 2024 --forum-id U0P622bfUN --output local_corpus/one-paper
```

The [ICLR adapter](docs/ICLR_YEARS.md) covers 2013, 2014 and 2017–2026. Check inferred headings in older free-text reviews before comparing sections across years. [Label the 2024 example](docs/CHAT_AND_MODELS.md#prepare-one-public-paper).

## Reuse and licensing

The code uses the MIT license. [CC BY 4.0](Data/LICENSE) covers individual model annotations, consensus labels, development model labels and both guidelines. See [licenses by material](LICENSE.md) for OpenReview content and human annotations, and [Publishing a fork](EXTENDING.md#publishing-a-fork) for reuse.
