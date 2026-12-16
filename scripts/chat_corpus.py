#!/usr/bin/env python3
"""Export paper packets for a chat UI and import the saved Markdown replies as one run."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import chat_annotation
    from .annotate_corpus import corpus_provenance, digest, inventory, prepared_provenance
    from .build_prompts import staged_directories
    from .corpus_adapter import file_sha256
else:
    import chat_annotation
    from annotate_corpus import corpus_provenance, digest, inventory, prepared_provenance
    from build_prompts import staged_directories
    from corpus_adapter import file_sha256


MANIFEST = "packet_manifest.json"
STAMP = "packet_id.txt"
MESSAGES = ("combined.txt", "system.txt", "user.txt")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def packet_name(paper):
    pid = paper["paper_id"]
    if (not isinstance(pid, str) or not pid.strip() or pid in (".", "..")
            or any(ch in "/\\" or ord(ch) < 32 for ch in pid)
            or paper["file"] != f"paper_{pid}.json"):
        raise ValueError(f"Paper ID {pid!r} must match a paper_<id>.json filename")
    return f"paper_{pid}"


def export_packets(prompts, output):
    papers = inventory(prompts)
    manifest_data = {"version": 1, "papers": papers, **prepared_provenance(prompts)}
    with staged_directories(output, None) as (stage, _):
        for paper in papers:
            packet = stage / packet_name(paper)
            source = prompts / paper["file"]
            payload = source.read_bytes()
            if digest(payload) != paper["prompt_sha256"]:
                raise ValueError(f"Prompt changed during export: {source}")
            args = argparse.Namespace(command="export", prompt=source, output=packet)
            chat_annotation.run(args, prompt_bytes=payload)
            (packet / "prompt.json").write_bytes(payload)
            paper["messages_sha256"] = {name: digest((packet / name).read_bytes()) for name in MESSAGES}
        manifest = json_bytes(manifest_data)
        (stage / MANIFEST).write_bytes(manifest)
        replies = stage / "replies"
        replies.mkdir()
        (replies / STAMP).write_text(digest(manifest) + "\n", encoding="ascii")


def verify_names(actual, expected, description):
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"{description}: missing {missing}, extra {extra}")


def read_manifest(packets, replies):
    raw = (packets / MANIFEST).read_bytes()
    packet_id = digest(raw)
    marker = replies / STAMP
    if not marker.is_file() or marker.read_text(encoding="ascii").strip() != packet_id:
        raise ValueError(f"{marker} must contain the ID of the exported packets used for these replies")
    manifest = json.loads(raw, object_pairs_hook=chat_annotation.unique_object)
    if manifest["version"] != 1 or not isinstance(manifest["papers"], list) or not manifest["papers"]:
        raise ValueError("Expected a version 1 packet manifest with at least one paper")
    papers = manifest["papers"]
    names = {packet_name(paper) for paper in papers}
    if len(names) != len(papers):
        raise ValueError("Duplicate paper in packet manifest")
    verify_names({p.name for p in packets.glob("paper_*") if p.is_dir()}, names, "Paper packets")
    verify_names({p.name for p in replies.glob("*.md") if p.is_file()}, {n + ".md" for n in names}, "Reply files")
    return raw, papers, packet_id, corpus_provenance(manifest, packets / MANIFEST)


def verified_prompt(directory, paper):
    path = directory / "prompt.json"
    payload = path.read_bytes()
    if digest(payload) != paper["prompt_sha256"]:
        raise ValueError(f"Exported prompt differs from its manifest: {path}")
    prompt = chat_annotation.parse_prompt(payload)
    if prompt["paper_id"] != paper["paper_id"] or prompt["num_comments"] != paper["num_comments"]:
        raise ValueError(f"Prompt ID or comment count differs from the packet manifest: {path}")
    for name in MESSAGES:
        if digest((directory / name).read_bytes()) != paper["messages_sha256"][name]:
            raise ValueError(f"Exported message differs from its manifest: {directory / name}")
    return payload


def import_replies(packets, replies, output, model, roles="combined", model_revision=None):
    manifest, papers, packet_id, provenance = read_manifest(packets, replies)
    results, failed = [], []
    with staged_directories(output, None) as (stage, _):
        (stage / MANIFEST).write_bytes(manifest)
        for paper in papers:
            name = packet_name(paper)
            payload = verified_prompt(packets / name, paper)
            # Capture the exact source bytes. The Markdown reader normalizes line endings.
            reply_bytes = (replies / (name + ".md")).read_bytes()
            incoming = stage / ".incoming.md"
            incoming.write_bytes(reply_bytes)
            destination = stage / "papers" / name
            args = argparse.Namespace(command="import", prompt=packets / name / "prompt.json",
                                      reply=incoming, output=destination, roles=roles, model=model,
                                      model_revision=model_revision, repair_of=None)
            try:
                chat_annotation.run(args, prompt_bytes=payload)
            except ValueError as error:
                failed.append(name)
                # Decoding errors occur before the per-paper parser writes its status.
                if not (destination / "run.json").exists():
                    (destination / "run.json").write_bytes(json_bytes({
                        "valid": False, "mode": "manual", "paper_id": paper["paper_id"], "roles": roles,
                        "model": model, "model_revision": model_revision, "prompt_sha256": paper["prompt_sha256"],
                        "expected_comments": paper["num_comments"], "issue": str(error)}))
            incoming.rename(destination / "source_reply.md")
            status = json.loads((destination / "run.json").read_text(encoding="utf-8"))
            results.append({"paper_id": paper["paper_id"], "expected_comments": paper["num_comments"],
                            "prompt_sha256": paper["prompt_sha256"], "valid": status["valid"],
                            "source_reply_sha256": digest(reply_bytes), "issue": status.get("issue")})
        run = {"version": 1, "mode": "manual", "model": model, "model_revision": model_revision,
               "roles": roles, "packet_manifest_sha256": packet_id, "valid": not failed, "papers": results,
               **provenance}
        if not failed:
            merged = stage / "all_codings.jsonl"
            with merged.open("wb") as stream:
                for paper in papers:
                    stream.write((stage / "papers" / packet_name(paper) / "all_codings.jsonl").read_bytes())
            run["codings_sha256"] = file_sha256(merged)
        (stage / "corpus_run.json").write_bytes(json_bytes(run))
    if failed:
        raise ValueError(f"Invalid replies for {', '.join(failed)}; see {output / 'corpus_run.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Prepare a corpus of single-paper chat packets")
    export.add_argument("--prompts", type=Path, required=True, help="Directory containing paper_<id>.json prompts")
    export.add_argument("--output", type=Path, required=True, help="New or empty packet directory")
    manual = commands.add_parser("import", help="Validate and combine a complete set of saved chat replies")
    manual.add_argument("--packets", type=Path, required=True, help="Directory created by export")
    manual.add_argument("--replies", type=Path, required=True,
                        help="Export's replies directory or a copy with packet_id.txt and paper_<id>.md replies")
    manual.add_argument("--model", required=True, help="Model identifier shown in the chat interface")
    manual.add_argument("--model-revision", help="Displayed version if known")
    manual.add_argument("--roles", choices=("combined", "separate"), default="combined")
    manual.add_argument("--output", type=Path, required=True, help="New or empty run directory")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            export_packets(args.prompts, args.output)
        else:
            import_replies(args.packets, args.replies, args.output, args.model, args.roles, args.model_revision)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"{args.command} complete: {args.output}")


if __name__ == "__main__":
    main()
