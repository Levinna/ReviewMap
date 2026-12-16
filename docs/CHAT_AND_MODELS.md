# Annotate a paper with a chat interface or another model

Run these commands from the repository root with Python 3.10 or newer. Each prompt contains the guideline, the paper context and the review segments for one paper. You can [try the two-comment demo](ICLR_YEARS.md#try-two-comments-offline) offline or use the public ICLR paper below.

## Use the browser interface

Run `python3 scripts/gui.py` and select **My reviews** or **Another year**. The app processes one paper at a time. For **My reviews**, paste one review per reviewer. Separate points with bullets or blank lines. Use **Preview comments** to check the section names and boundaries. You can go back and edit the text.

The score and confidence switch controls the two header fields in the prompt. Scores in the pasted text stay there. The parser skips sections headed “Paper Summary” or “Summary of the paper” and retains a plain “Summary”. Remove private notes and identifying details before sharing. Use only services permitted for your review material.

* **Label by hand** works offline. Read the [guideline](../Data/guidelines/annotation_guideline.md), assign each comment an act and its applicable attributes, and note evidence for grounded CAL judgments.
* **Paste a chat reply** gives you the combined prompt. Copy it to your chosen chat interface and paste the full Markdown reply back. The app checks comment IDs and act-specific fields. Use the same paper and settings for both steps.
* **Run the connected model** appears when you start the app with a Chat Completions endpoint. For example, if you already serve a model called `local-model` on port 8000, run

```bash
python3 scripts/gui.py model --base-url http://127.0.0.1:8000/v1 --model local-model
```

Use your server’s URL and model name. For authentication, pass the name of a shell variable with `--api-key-env MODEL_API_KEY`. The app sends the guideline and paper input as separate system and user messages. Add `--retry-format` to allow one correction or `--json-schema` to request structured output on a compatible server. See `python3 scripts/gui.py model --help` for settings.

**Save run** downloads a JSON object mapping filenames to the prompt, reply, settings and validated rows. **Save failed run** preserves malformed or truncated replies. Keep downloads private because they contain review text and may include endpoint details.

Open the exact URL printed in the terminal and keep its session token private. On a trusted remote machine, run `python3 scripts/gui.py --no-browser --port 8765`. On your computer, keep `ssh -N -L 8765:127.0.0.1:8765 user@host` running while you use the printed `127.0.0.1` URL.

For a multi-model panel or a batch of papers, use the [experiment guide](../EXTENDING.md).

## Prepare one public paper

The [example paper](https://openreview.net/forum?id=U0P622bfUN) has four public reviews in the 2024 snapshot. Download them once with the command below. If you already collected this paper from the README, continue at **Build its prompt**.

```bash
python3 scripts/iclr_corpus.py collect --snapshot --year 2024 --forum-id U0P622bfUN \
  --output local_corpus/one-paper
```

**Build its prompt** from the local data. The 37 segments and their original text are in `local_corpus/one-paper/2024/segmented_comments.jsonl`.

```bash
python3 scripts/build_prompts.py --data-dir local_corpus/one-paper/2024 \
  --guideline Data/guidelines/annotation_guideline.md --prompts-dir local_runs/2024-prompts
```

The [study prompts](STUDY_REPRODUCTION.md#study-inputs) include the title, abstract, available keywords and review comments with score and confidence headers. Models quote claims from the abstract. The introduction and conclusion mentioned in the guideline are outside the model input.

## Try one paper in a chat interface

Export the prompt prepared above. Building, exporting and importing all run locally.

```bash
prompt=local_runs/2024-prompts/paper_U0P622bfUN.json
python3 scripts/chat_annotation.py export --prompt "$prompt" --output local_runs/2024-chat
```

1. Open a new conversation. If the interface has a system-instructions field, put `local_runs/2024-chat/system.txt` there and send `user.txt` as the user message. Use `--roles separate` on import.
2. If the interface has a single message box, send the entire contents of `combined.txt` in one message and use `--roles combined`.
3. Save the full reply, including the claims and the six-column coding table, in `local_runs/2024-answer.md`. The table should cover all 37 comment IDs. Use the model identifier shown by the interface.

```bash
model='model identifier shown by your interface'
python3 scripts/chat_annotation.py import --prompt "$prompt" \
  --reply local_runs/2024-answer.md --model "$model" --roles combined \
  --output local_runs/panel/chat-ui/U0P622bfUN/run_1
```

Each import saves the reply in `reply.md` and validation details in `run.json`. The importer checks comment IDs and act-specific fields. It accepts empty claims or notes, so check claim quotations against the abstract and grounding evidence against the review. Join a successful `all_codings.jsonl` to the source on `(paper_id, reviewer_id, comment_id)`. Use a new directory for each attempt.

## Send the same prompt to a different model

Start with the [prepared 2024 prompt](#prepare-one-public-paper). Use an endpoint that accepts Chat Completions with system and user messages. For example, if you have vLLM and hardware to serve this checkpoint, start it in a separate terminal. The initial model download requires network access. [Qwen2.5-7B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [vLLM online serving](https://docs.vllm.ai/en/latest/serving/online_serving/)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000
```

Run the client in your working terminal.

```bash
prompt=local_runs/2024-prompts/paper_U0P622bfUN.json
python3 scripts/chat_annotation.py run --prompt "$prompt" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-7B-Instruct \
  --temperature 0.0 --max-tokens 4096 --output local_runs/panel/qwen25/U0P622bfUN/run_1
```

For another server, substitute its base URL and model name. Pass the name of the environment variable holding the key with `--api-key-env`. For other API protocols, send `system.txt` and `user.txt` through the provider’s SDK and import the Markdown reply with `--roles separate`.

Choose a context window and an output budget that fit the prompt and the full table. Both this client and the [batch client](../EXTENDING.md#annotate-with-a-local-or-hosted-model) send `max_tokens=4096` and `temperature=0.0` by default.

- If the server expects `max_completion_tokens`, add `--token-parameter max_completion_tokens`. Set the budget with `--max-tokens` in either case.
- If the server controls sampling, replace `--temperature 0.0` with `--omit-temperature` to leave the field out of the request.
- Use `--seed` if supported and `--model-revision` to record a checkpoint. For local models, also record the server version, chat template and precision.

If the server rejects a parameter, check the HTTP status and parameter hint. Changed settings require a fresh output directory.

Each call handles one paper. `run.json` records the prompt hash, model, message roles, time, validation result and requested settings, plus any model name, finish reason and token usage returned by the server.

## Request structured output from a model server

Add `--json-schema` if the endpoint supports strict JSON Schema in Chat Completions.

```bash
python3 scripts/chat_annotation.py run --prompt "$prompt" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-7B-Instruct \
  --temperature 0.0 --max-tokens 4096 --json-schema --output local_runs/json/U0P622bfUN
```

The client appends `json-instructions.txt` to the user message and sends the schema in `response-format.json`. The answer contains claims and one entry per comment ID in `rows`. Inspect `reply.json` for the answer and `run.json` for validation results. Record which models used structured output when comparing them with Markdown runs.

## Request one format correction

On a Markdown API run, add `--retry-format` to allow a second turn after a validation error. The client sends the model’s first answer and a correction request listing the failed check, expected IDs and fields. A second invalid table ends the run.

In a chat interface, import the first reply to see which check failed. Paste `format-request.txt` into **the same conversation**. Save the full answer as `local_runs/2024-corrected-answer.md` and point `--repair-of` at the first attempt. Keep the prompt, model, revision and roles unchanged.

```bash
python3 scripts/chat_annotation.py import --prompt "$prompt" --model "$model" --roles combined \
  --reply local_runs/2024-corrected-answer.md --repair-of local_runs/panel/chat-ui/U0P622bfUN/run_1 \
  --output local_runs/corrected/chat-ui/U0P622bfUN/run_1
```

The new directory contains both replies, the correction request and a per-turn record in `run.json`. Count both turns as one run.

## Use a different year's reviews

Set `--data-dir` to the directory for the [edition you collected](ICLR_YEARS.md). Prompts retain the IDs and section names in `segmented_comments.jsonl`. Keep that file and the parser version with your run. Check older free-text headings against the reviews before comparing sections across years.

## Combine single-paper runs into a panel

To form a new panel, collect three responses from each of three models to the same prompt. Keep the checkpoint and sampling settings fixed within a model. Give each response a fresh conversation and run directory, such as `local_runs/panel/qwen25/U0P622bfUN/run_2`.

Save the configuration below as `local_runs/panel.json` with your own model names and paths. Use the comments file next to the prompt manifest so the aggregator can check the text and section of each comment. Give each model its own parent directory for `run_1`, `run_2` and `run_3`. For a corrected reply, use the successful output for that run. Model order breaks a three-way act tie.

```json
{
  "condition": "one-paper-chat-panel",
  "comments": ["local_runs/2024-prompts/segmented_comments.jsonl"],
  "models": [
    {"name": "chat-ui", "dirs": ["local_runs/panel/chat-ui/U0P622bfUN"]},
    {"name": "qwen25", "dirs": ["local_runs/panel/qwen25/U0P622bfUN"]},
    {"name": "third-model", "dirs": ["local_runs/panel/third-model/U0P622bfUN"]}
  ]
}
```

Aggregate all nine responses against the 37 source segments.

```bash
python3 scripts/aggregate_v2.py --config local_runs/panel.json --output local_runs/panel-results
```

Read `final_consensus.jsonl` for the per-comment panel labels and `summary.json` for coverage and agreement. For multiple papers, list each per-paper directory under its model’s `dirs` and supply their source segments. For a whole corpus, the [batch client](../EXTENDING.md#annotate-with-a-local-or-hosted-model) accepts one prepared directory and the [validation command](../EXTENDING.md#compare-annotations) compares human, chat, or local-model labels by comment ID.
