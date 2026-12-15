"""
Send prompts to a vLLM server and collect annotation results.

See docs/STUDY_REPRODUCTION.md for the study checkpoints and server settings.
CLI defaults are generic; explicit experiment settings are shown below.

Usage:
    python scripts/run_annotation.py \
        --prompts-dir prompts/ \
        --output-dir results/model_a/ \
        --api-url http://localhost:8000/v1 \
        --model-name "nemotron-3-super" \
        --temperature 0.6 --max-tokens 20000 --retry-max 3
"""

import argparse
import json
import re
import time
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════
# RESPONSE PARSING
# ═══════════════════════════════════════════════════════════════════════

def normalize_code(raw):
    """Normalize code labels to canonical form (ASM/CAL/FLAG)."""
    s = raw.strip().upper()
    if s in ('ASM', 'CAL', 'FLAG'):
        return s
    # Map old labels
    if s in ('P1', 'P2', 'P1∩P2', 'P1/P2', 'P1&P2', 'NE'):
        return 'ASM'
    return raw.strip()


def normalize_yes_no(raw):
    """Normalize yes/no fields."""
    s = raw.strip().lower()
    if s in ('yes', 'y', 'true', '1'):
        return 'yes'
    if s in ('no', 'n', 'false', '0'):
        return 'no'
    if s in ('na', 'n/a', '-', '—', ''):
        return 'NA'
    return raw.strip()


def normalize_polarity(raw):
    """Normalize polarity fields (pos/neg/neu)."""
    s = raw.strip().lower()
    if s in ('pos', 'positive', '+'):
        return 'pos'
    if s in ('neg', 'negative', '-'):
        return 'neg'
    if s in ('neu', 'neutral', '0'):
        return 'neu'
    if s in ('na', 'n/a', '—', ''):
        return 'NA'
    return raw.strip()


def normalize_severity(raw):
    """Normalize severity fields (major/minor)."""
    s = raw.strip().lower()
    if s in ('major', 'maj'):
        return 'major'
    if s in ('minor', 'min'):
        return 'minor'
    if s in ('na', 'n/a', '—', '-', ''):
        return 'NA'
    return raw.strip()


def strip_thinking(text):
    """Remove model reasoning traces before parsing the coding table.

    Qwen 3.5 thinking mode emits matched <think>...</think> pairs.
    Nemotron 3 Super (a reasoning model) emits a reasoning trace terminated by a
    bare </think> with no opening tag; that scratch work can itself contain a
    draft coding table, so everything up to and including the final </think>
    must be dropped or the draft rows get parsed alongside the real ones.
    """
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # Nemotron: dangling close tag, no opening tag -> keep only the final answer.
    if '<think>' not in text and '</think>' in text:
        text = text.rsplit('</think>', 1)[1]
    return text.strip()


def parse_claims(text):
    """Extract claims list from response."""
    claims = []
    # Look for numbered claims after "### Claims" or "## Claims"
    claims_match = re.search(r'#{2,3}\s*Claims\s*\n(.*?)(?=\n#{2,3}\s|\Z)', text, re.DOTALL)
    if claims_match:
        for line in claims_match.group(1).strip().split('\n'):
            line = line.strip()
            # Match "1. claim text" or "- claim text"
            m = re.match(r'^(?:\d+[\.\)]\s*|[-*]\s*)(.*)', line)
            if m and m.group(1).strip():
                claims.append(m.group(1).strip())
    return claims


def split_unique_id(uid):
    """Split reviewer-unique ID back into (reviewer_short, comment_id).
    e.g. 'BY7t_S1' -> ('BY7t', 'S1')"""
    parts = uid.rsplit('_', 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return '', uid


# v14: 6 columns. comment_id | code | claim_relevant | standard_relevant | grounded | note
V14_TABLE_RE = re.compile(
    r'\|\s*(\w+_[A-Z]+\d+[a-z]?)\s*\|'
    r'\s*([^|]+)\|'  # code
    r'\s*([^|]+)\|'  # claim_relevant
    r'\s*([^|]+)\|'  # standard_relevant
    r'\s*([^|]+)\|'  # grounded
    r'\s*([^|]*)\|'  # note
)
# v15: 7 columns. comment_id | code | polarity | claim_relevant | standard_relevant | grounded | note
V15_TABLE_RE = re.compile(
    r'\|\s*(\w+_[A-Z]+\d+[a-z]?)\s*\|'
    r'\s*([^|]+)\|'  # code
    r'\s*([^|]+)\|'  # polarity
    r'\s*([^|]+)\|'  # claim_relevant
    r'\s*([^|]+)\|'  # standard_relevant
    r'\s*([^|]+)\|'  # grounded
    r'\s*([^|]*)\|'  # note
)
# v16: 5 columns. comment_id | code | grounded | severity | note
V16_TABLE_RE = re.compile(
    r'\|\s*(\w+_[A-Z]+\d+[a-z]?)\s*\|'
    r'\s*([^|]+)\|'  # code
    r'\s*([^|]+)\|'  # grounded
    r'\s*([^|]+)\|'  # severity
    r'\s*([^|]*)\|'  # note
)
# v16plus: 7 columns. comment_id | code | grounded | severity | claim_relevant | standard_relevant | note
V16PLUS_TABLE_RE = re.compile(
    r'\|\s*(\w+_[A-Z]+\d+[a-z]?)\s*\|'
    r'\s*([^|]+)\|'  # code
    r'\s*([^|]+)\|'  # grounded
    r'\s*([^|]+)\|'  # severity
    r'\s*([^|]+)\|'  # claim_relevant
    r'\s*([^|]+)\|'  # standard_relevant
    r'\s*([^|]*)\|'  # note
)


def detect_schema(text):
    """Detect v14/v15/v16/v16plus from the table header.

    A real markdown table header is followed by a separator row (|---|---|...).
    We require this to skip fake headers the model sometimes prints in
    plaintext "Thinking Process:" scratch output.
    """
    # Find header rows that are immediately followed by a markdown separator.
    header_re = re.compile(
        r'(\|[^|\n]*comment_id[^\n]*\|)\s*\n\s*\|[\s\-:|]+\|',
        re.IGNORECASE,
    )
    headers = [m.group(1) for m in header_re.finditer(text)]
    if not headers:
        # Fall back: any header line, even without separator below
        m = re.search(r'\|[^|\n]*comment_id[^|\n]*\|[^\n]*\|', text, re.IGNORECASE)
        if m:
            headers = [m.group(0)]
    if not headers:
        return 'v14'
    # Prefer the last header (closest to the actual table)
    header = headers[-1].lower()
    has_polarity = 'polarity' in header
    has_severity = 'severity' in header
    has_claim = 'claim_relevant' in header
    if has_polarity:
        return 'v15'
    if has_severity and has_claim:
        return 'v16plus'
    if has_severity:
        return 'v16'
    return 'v14'


def parse_coding_table(text):
    """Parse markdown coding table from LLM response. Auto-detects v14/v15/v16/v16plus."""
    text = strip_thinking(text)
    schema = detect_schema(text)
    codings = []

    if schema == 'v15':
        for m in V15_TABLE_RE.finditer(text):
            codings.append({
                'comment_id': m.group(1).strip(),
                'code': normalize_code(m.group(2)),
                'polarity': normalize_polarity(m.group(3)),
                'claim_relevant': normalize_yes_no(m.group(4)),
                'standard_relevant': normalize_yes_no(m.group(5)),
                'grounded': normalize_yes_no(m.group(6)),
                'severity': 'NA',
                'note': m.group(7).strip(),
                '_schema': 'v15',
            })
    elif schema == 'v16plus':
        for m in V16PLUS_TABLE_RE.finditer(text):
            codings.append({
                'comment_id': m.group(1).strip(),
                'code': normalize_code(m.group(2)),
                'polarity': 'NA',
                'grounded': normalize_yes_no(m.group(3)),
                'severity': normalize_severity(m.group(4)),
                'claim_relevant': normalize_yes_no(m.group(5)),
                'standard_relevant': normalize_yes_no(m.group(6)),
                'note': m.group(7).strip(),
                '_schema': 'v16plus',
            })
    elif schema == 'v16':
        for m in V16_TABLE_RE.finditer(text):
            codings.append({
                'comment_id': m.group(1).strip(),
                'code': normalize_code(m.group(2)),
                'polarity': 'NA',
                'grounded': normalize_yes_no(m.group(3)),
                'severity': normalize_severity(m.group(4)),
                'claim_relevant': 'NA',
                'standard_relevant': 'NA',
                'note': m.group(5).strip(),
                '_schema': 'v16',
            })
    else:
        for m in V14_TABLE_RE.finditer(text):
            codings.append({
                'comment_id': m.group(1).strip(),
                'code': normalize_code(m.group(2)),
                'claim_relevant': normalize_yes_no(m.group(3)),
                'standard_relevant': normalize_yes_no(m.group(4)),
                'grounded': normalize_yes_no(m.group(5)),
                'note': m.group(6).strip(),
                '_schema': 'v14',
            })

    return codings


def validate_codings(codings, expected_ids):
    """Validate parsed codings against expected comment IDs."""
    valid_codes = {'ASM', 'CAL', 'FLAG'}
    issues = []

    parsed_ids = [c['comment_id'] for c in codings]
    expected_set = set(expected_ids)
    parsed_set = set(parsed_ids)

    missing = expected_set - parsed_set
    extra = parsed_set - expected_set

    if missing:
        issues.append(f"Missing comment_ids: {sorted(missing)}")
    if extra:
        issues.append(f"Extra comment_ids: {sorted(extra)}")

    valid_polarities = {'pos', 'neg', 'neu', 'NA'}
    valid_severities = {'major', 'minor', 'NA'}
    for c in codings:
        if c['code'] not in valid_codes:
            issues.append(f"{c['comment_id']}: invalid code '{c['code']}'")
        schema = c.get('_schema', 'v14')
        # claim/standard required for v14/v15/v16plus ASM (not v16)
        if schema in ('v14', 'v15', 'v16plus') and c['code'] == 'ASM':
            if c['claim_relevant'] not in ('yes', 'no'):
                issues.append(f"{c['comment_id']}: ASM but claim_relevant='{c['claim_relevant']}'")
            if c['standard_relevant'] not in ('yes', 'no'):
                issues.append(f"{c['comment_id']}: ASM but standard_relevant='{c['standard_relevant']}'")
        if c['code'] == 'CAL':
            if c['grounded'] not in ('yes', 'no'):
                issues.append(f"{c['comment_id']}: CAL but grounded='{c['grounded']}'")
        if c.get('polarity', 'NA') not in valid_polarities:
            issues.append(f"{c['comment_id']}: invalid polarity '{c['polarity']}'")
        # severity required for v16/v16plus
        if schema in ('v16', 'v16plus'):
            if c['severity'] not in ('major', 'minor'):
                issues.append(f"{c['comment_id']}: invalid severity '{c['severity']}'")
        elif c.get('severity', 'NA') not in valid_severities:
            issues.append(f"{c['comment_id']}: invalid severity '{c['severity']}'")

    return issues


# ═══════════════════════════════════════════════════════════════════════
# ANNOTATION RUNNER
# ═══════════════════════════════════════════════════════════════════════

def annotate_paper(client, model_name, prompt_data, max_tokens, temperature):
    """Send a single paper's prompt to the model and get response."""
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": prompt_data['system_message']},
            {"role": "user", "content": prompt_data['user_message']},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content


def main():
    from openai import OpenAI
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description='Run LLM annotation')
    parser.add_argument('--prompts-dir', type=str, required=True)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--api-url', type=str, default='http://localhost:8000/v1')
    parser.add_argument('--model-name', type=str, required=True)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--retry-max', type=int, default=3)
    args = parser.parse_args()

    prompts_dir = Path(args.prompts_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url=args.api_url, api_key="not-needed")

    # Load manifest
    with open(prompts_dir / 'manifest.json', encoding="utf-8") as f:
        manifest = json.load(f)

    # Check for already-completed papers (resume support)
    completed = set()
    for p in output_dir.glob('paper_*.json'):
        completed.add(p.stem.replace('paper_', ''))

    remaining = [m for m in manifest if m['paper_id'] not in completed]
    print(f"Total: {len(manifest)}, Completed: {len(completed)}, Remaining: {len(remaining)}")

    failed_papers = []
    all_codings_path = output_dir / 'all_codings.jsonl'

    for item in tqdm(remaining, desc="Annotating"):
        pid = item['paper_id']
        prompt_path = prompts_dir / f'paper_{pid}.json'

        with open(prompt_path, encoding='utf-8') as f:
            prompt_data = json.load(f)

        expected_ids = prompt_data['expected_comment_ids']
        result = None

        for attempt in range(1, args.retry_max + 1):
            try:
                raw_response = annotate_paper(
                    client, args.model_name, prompt_data,
                    args.max_tokens, args.temperature
                )

                claims = parse_claims(raw_response)
                codings = parse_coding_table(raw_response)
                issues = validate_codings(codings, expected_ids)

                parsed_ids = {c['comment_id'] for c in codings}
                missing = set(expected_ids) - parsed_ids

                result = {
                    'paper_id': pid,
                    'model': args.model_name,
                    'claims': claims,
                    'codings': codings,
                    'raw_response': raw_response,
                    'num_expected': len(expected_ids),
                    'num_parsed': len(codings),
                    'parse_success': len(missing) == 0 and len(issues) == 0,
                    'issues': issues,
                    'attempt': attempt,
                }

                # Succeed if all IDs parsed (even with minor validation issues)
                if not missing:
                    break
                else:
                    print(f"\n  {pid} attempt {attempt}: missing {len(missing)} IDs, retrying...")

            except Exception as e:
                print(f"\n  {pid} attempt {attempt}: error — {e}")
                if attempt == args.retry_max:
                    result = {
                        'paper_id': pid,
                        'model': args.model_name,
                        'claims': [],
                        'codings': [],
                        'raw_response': str(e),
                        'num_expected': len(expected_ids),
                        'num_parsed': 0,
                        'parse_success': False,
                        'issues': [f'Error: {e}'],
                        'attempt': attempt,
                    }
                time.sleep(2)

        # Save per-paper result
        with open(output_dir / f'paper_{pid}.json', 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        if not result['parse_success']:
            failed_papers.append(pid)

    # Rebuild aggregate all_codings.jsonl from all per-paper results
    print("\nBuilding all_codings.jsonl...")

    all_codings = []
    for result_file in sorted(output_dir.glob('paper_*.json')):
        with open(result_file, encoding='utf-8') as f:
            result = json.load(f)
        pid = result['paper_id']
        for coding in result['codings']:
            # Split unique ID (e.g. BY7t_S1) back into reviewer_id + comment_id
            uid = coding['comment_id']
            reviewer_short, comment_id = split_unique_id(uid)
            all_codings.append({
                'paper_id': pid,
                'reviewer_id': f'Reviewer_{reviewer_short}' if reviewer_short else 'unknown',
                'comment_id': comment_id,
                'code': coding['code'],
                'polarity': coding.get('polarity', 'NA'),
                'claim_relevant': coding.get('claim_relevant', 'NA'),
                'standard_relevant': coding.get('standard_relevant', 'NA'),
                'grounded': coding.get('grounded', 'NA'),
                'severity': coding.get('severity', 'NA'),
                'note': coding.get('note', ''),
                'schema': coding.get('_schema', 'v14'),
            })

    with open(all_codings_path, 'w', encoding='utf-8') as f:
        for c in all_codings:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    print(f"\nDone. {len(all_codings)} codings saved to {all_codings_path}")
    if failed_papers:
        print(f"Failed papers ({len(failed_papers)}): {failed_papers}")


if __name__ == '__main__':
    main()
