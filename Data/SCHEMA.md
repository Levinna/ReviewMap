# ReviewMap data schema

Join study comments on `(paper_id, reviewer_id, comment_id)`. The study keeps
OpenReview paper IDs and reviewer pseudonyms. Use `coding_key` to normalize
parsed rows whose `comment_id` includes the reviewer prefix. Development labels
use `(paper_id, comment_uid)`, with the reviewer prefix in `comment_uid`.

## Corpus, prompts, and parsed runs

`corpus_manifest.json` lists the original paper IDs and relative input paths for
the initial 150-paper (`main`), additional 350-paper (`batch2`), and 12-paper
development (`dev`) partitions. `raw_reviews.jsonl` contains only `paper_id`,
`reviewer_id`, `strengths_raw`, `weaknesses_raw`, and `questions_raw`.
`segmented_comments.jsonl` contains `paper_id`, `reviewer_id`, `comment_section`,
`comment_id`, and `comment_text`. Each partition has its own segmentation profile.

Each prompt JSON stores the system and user messages for one paper. Main prompts
include reviewer score and confidence headers. Sensitivity prompts omit both.

The parsed runs preserve repeated and extra keys, missing fields and raw `NA`
values. Aggregation takes the last row per expected key in file order, ignores
extra keys and treats absent rows as missing votes. `FLAG` counts as a vote.

The model’s `note` may be blank even when `grounded = yes`. Check the review
text for evidence. The analysis ignores the legacy columns `polarity`,
`severity` and `schema` in parsed runs.

New experiment reports use `segment_inventory_sha256` to identify the mapping from
each paper, reviewer and comment ID to its section and text. The digest is
independent of file row order and of the score/confidence header setting.
When comparing older label-only files, consult `inputs.segment_verification`
in the comparison report to see which inputs could only be matched by ID.

## Final annotations

`main/aggregation/final_consensus.jsonl` and its sensitivity counterpart each
contain 17,654 rows. In `reviewmap-aggregation-v2`, `code` records the dominant
evaluative act, assessment (ASM) or calibration (CAL). FLAG is the fallback
when neither act can be assigned. It takes no attributes.

| Field | Applicable act | Values |
|---|---|---|
| `claim_relevant` (P1) | ASM | yes, no, unresolved, not_applicable |
| `standard_relevant` (P2) | ASM | yes, no, unresolved, not_applicable |
| `grounded` | CAL | yes, no, unresolved, not_applicable |

At each voting stage, an attribute needs two matching yes/no votes from voters
who chose the selected act. `unresolved` means insufficient agreement.
`not_applicable` means the act does not take that attribute. Only `no` counts
as a negative answer.

`_attribute_support` records eligibility, votes, exclusions and status.
`_act_support` records vote counts and agreement tiers. Act ties follow run
order (1–3), then model order (Qwen, Nemotron, Gemma). Use the tier to
distinguish a tie-break from a majority.

The guideline requires at least one yes for ASM. Independent field votes produced
40 main-condition ASM comments with P1=P2=no. The consensus file records both
votes as cast.

## Development validation

`dev/validation/labels.jsonl` contains 470 rows with act labels from H1
(the author annotator) and H2–H5 (ML graduate students), 18 model-run columns,
six model votes and two panel votes. Null marks a missing output. Two Gemma
items have one available run. `protocol.json` documents reading materials,
voting order and the human tie rule.

In `dev/validation/diagnostics.json`, `dev.leave_one_annotator_out` holds panel
labels fixed and recomputes the human reference after omitting each annotator.
It reports ties, reference CAL counts, agreement, and CAL precision and recall.
`dev.shared_CAL_disagreements` counts comments that both panels code as CAL
and the five-human reference codes as ASM or FLAG.

## Summaries and interpretation

Within-model Fleiss’ κ uses three raw runs. Between-model Cohen’s κ uses
pairs of model labels. Attribute comparisons require the applicable act and a
binary value from each voter, so the sample can vary by field. See
`matched_intra_inter_sensitivity` in `main/aggregation/summary.json` for
comparisons on the same comments.

`analysis/corpus_metrics.json` reports `comment_length` for main-condition
Strengths and Weaknesses. Length is the number of whitespace-separated words
in a released segment. Each band's upper bound is inclusive. Standardized
shares weight both sections by the pooled number of comments in each band.

`reference/original_acts.jsonl` stores the three key fields and the original
act for each comment. `reproduce.py` checks the recomputed acts against this file.
