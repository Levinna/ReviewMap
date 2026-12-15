"""Join one paper's review text to the votes behind a saved ReviewMap panel."""

import hashlib
import json
from pathlib import Path

if __package__:
    from . import aggregate_v2 as agg
else:
    import aggregate_v2 as agg


def _paper_rows(paths, paper_id):
    """Stream the study and aggregate_v2 files, which use unescaped UTF-8 IDs."""
    needle = json.dumps(paper_id, ensure_ascii=False).encode()
    for path in paths:
        with path.open("rb") as stream:
            for line in stream:
                if needle in line:
                    row = json.loads(line)
                    if row["paper_id"] == paper_id:
                        yield row


def _index(rows):
    result = {}
    for row in rows:
        key = agg.coding_key(row)
        if key in result:
            raise ValueError(f"Duplicate source or panel comment {key}")
        result[key] = row
    return result


def _study(paper_id, config, expected):
    sources = [agg.ROOT / path for path in config["comments"]]
    papers = list(_paper_rows([p.with_name("papers.jsonl") for p in sources], paper_id))
    reviews = list(_paper_rows([p.with_name("reviews_metadata.jsonl") for p in sources], paper_id))
    scores = {r["reviewer_id"]: r["reviewer_score"] for r in reviews}
    if len(papers) != 1 or len(scores) != len(reviews) or any(
            row["reviewer_id"] not in scores for row in expected.values()):
        raise ValueError(f"Study metadata mismatch for {paper_id}")

    models = []
    for model in config["models"]:
        runs = []
        for n in (1, 2, 3):
            paths = [agg.ROOT / d / f"run_{n}" / "all_codings.jsonl" for d in model["dirs"]]
            # Only raw runs permit duplicates. Keep the last vote in file order.
            runs.append({agg.coding_key(r): r for r in _paper_rows(paths, paper_id)})
        models.append(agg.aggregate(expected, runs, "runs"))
    return papers[0]["paper_title"], scores, models


def _custom_source(comments, panel, paper_id):
    manifest = json.loads((panel / "manifest.json").read_bytes())
    config = manifest["config"]
    # aggregate_v2 records the comments first. Never open paths from the manifest.
    if manifest["schema"] != agg.VERSION or len(config["comments"]) != 1:
        raise ValueError("Expected a v2 panel built from one prepared comments file")
    payload = comments.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["inputs"][0]["sha256"]:
        raise ValueError("Comments SHA-256 differs from the panel manifest")
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    digest = agg.segment_inventory_sha256(rows)
    if "segment_inventory_sha256" in manifest and (
            manifest["segment_inventory_sha256"] != digest or
            manifest["segment_inventory_papers"] != sorted({row["paper_id"] for row in rows})):
        raise ValueError("Segment inventory differs from the panel manifest")
    return config, _index(row for row in rows if row["paper_id"] == paper_id)


def _model_rows(path, paper_id, expected):
    rows = _index(_paper_rows([path], paper_id))
    if rows.keys() != expected.keys():
        raise ValueError(f"{path.name} has different comment IDs for {paper_id}")
    for key, row in rows.items():
        if row["schema"] != agg.VERSION or any(
                row[k] != expected[key][k] for k in ("reviewer_id", "comment_id")):
            raise ValueError(f"Model row does not match the source for {key}")
    return rows


def _comment(source, score, votes, final):
    fields = {}
    for field, target in agg.TARGETS.items():
        if final["code"] == target:
            counts = final["_attribute_support"][field]
            fields[field] = dict(value=final[field], yes=counts["yes"], no=counts["no"],
                                 eligible=counts["eligible_voters"])
    return dict(reviewer_id=source["reviewer_id"], comment_id=source["comment_id"],
                comment_section=source["comment_section"], comment_text=source["comment_text"],
                score=score, votes=[act if act in agg.ACTS else None for act in votes],
                code=final["code"], fields=fields)


def load_paper(paper_id, *, comments=None, panel=None):
    """Return source-order comments and verified model votes for one paper."""
    if (comments is None) != (panel is None):
        raise ValueError("Supply comments and panel together")
    try:
        if comments is None:
            config = agg.default_config()
            panel = agg.ROOT / "Data/main/aggregation"
            paths = [agg.ROOT / path for path in config["comments"]]
            expected = _index(_paper_rows(paths, paper_id))
        else:
            panel = Path(panel)
            config, expected = _custom_source(Path(comments), panel, paper_id)
        if not expected:
            raise ValueError(f"No comments for paper {paper_id!r}")

        summary = json.loads((panel / "summary.json").read_bytes())
        names = [model["name"] for model in config["models"]]
        if (len(names) != 3 or len(set(names)) != 3 or summary["model_order"] != names
                or summary["schema"] != agg.VERSION or summary["condition"] != config["condition"]
                or any(not n.strip() or n in (".", "..") or "/" in n or "\\" in n for n in names)):
            raise ValueError("Expected the same three ordered models and condition in the v2 panel")
        if comments is None:
            title, scores, models = _study(paper_id, config, expected)
            names = [name.capitalize() for name in names]
        else:
            title, scores = "", {}
            models = [_model_rows(panel / "models" / f"{n}.jsonl", paper_id, expected) for n in names]
        final = _index(_paper_rows([panel / "final_consensus.jsonl"], paper_id))
        if agg.aggregate(expected, models, "models") != final:
            raise ValueError(f"Saved panel consensus differs from the model votes for {paper_id}")

        rows = [_comment(row, scores.get(row["reviewer_id"]), [m[key]["code"] for m in models], final[key])
                for key, row in expected.items()]
        return dict(paper_id=paper_id, title=title, models=names, comments=rows)
    except (KeyError, IndexError, AttributeError, TypeError) as error:
        raise ValueError(f"Malformed ReviewMap data for paper {paper_id!r}: {error}") from error
