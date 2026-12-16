import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_annotations as validation
from scripts.corpus_adapter import normalize_sections, segment_inventory_sha256


class ValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.comments = [
            {"paper_id": "alpha", "reviewer_id": "reader_x", "comment_id": "W_1"},
            {"paper_id": "alpha", "reviewer_id": "second", "comment_id": "W_1"},
            {"paper_id": "beta", "reviewer_id": "reader_x", "comment_id": "W_1"},
        ]
        self.inventory = self.write("comments", [
            dict(row, comment_section="Review", comment_text='One\t"question"\r\n다음 줄', code="FLAG")
            for row in self.comments])

    def write(self, name, rows):
        path = self.tmp / (name + ".jsonl")
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    def test_independent_templates_round_trip_and_vote_by_key(self):
        first, second = self.tmp / "first.tsv", self.tmp / "second.jsonl"
        validation.write_template([self.inventory], ["reader a"], first)
        validation.write_template([self.inventory], ["reader β"], second)
        with first.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            fields, ratings = reader.fieldnames, list(reader)
        self.assertNotIn("code", fields)
        self.assertEqual(ratings[0]["comment_text"], 'One\t"question"\r\n다음 줄')
        self.assertTrue(all(row["rater:reader a"] == "" for row in ratings))
        for row, value in zip(ratings, ["FLAG", "CAL", "FLAG"]):
            row["rater:reader a"] = value
        with first.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, dialect="excel-tab")
            writer.writeheader()
            writer.writerows(reversed(ratings))
        json_rows = [json.loads(line) for line in second.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(json_rows[0]["human_labels"], {"reader β": None})
        self.assertNotIn("code", json_rows[0])
        for row, value in zip(json_rows, ["CAL", "ASM", "FLAG"]):
            row["human_labels"]["reader β"] = value
        self.write("second", json_rows)
        p1 = self.write("run-A", [dict(self.comments[2], code="CAL")])
        p2 = self.write("run-B", [dict(row, code="CAL") for row in reversed(self.comments[:2])])
        result = validation.compare([first, second], [p1, p2], [self.inventory])
        self.assertEqual(result["reference"]["raters"], ["reader a", "reader β"])
        self.assertEqual(result["reference"]["tied_modes"], 2)
        stats = result["comparison"]
        self.assertEqual(stats["reference_distribution"], {"ASM": 1, "CAL": 1, "FLAG": 1})
        self.assertEqual(stats["cohen_kappa"], 0)
        self.assertAlmostEqual(stats["raw_agreement"], 1 / 3)
        self.assertEqual(stats["cal"], {"true_positives": 1, "false_positives": 2, "false_negatives": 0,
                                        "precision": 1 / 3, "recall": 1})
        self.assertEqual(stats["confusion_rows_reference_columns_prediction"]["FLAG"]["CAL"], 1)
        self.assertEqual(result["coverage"]["scored_fraction"], 1)
        for annotated in (first, second):
            previous = annotated.read_bytes()
            with self.assertRaises(FileExistsError):
                validation.write_template([self.inventory], ["new"], annotated)
            self.assertEqual(annotated.read_bytes(), previous)

    def test_input_hashes_and_compact_run_manifests_for_both_conditions(self):
        source = self.write("inventory", [self.comments[0]])
        ref_dir, pred_dir = self.tmp / "api", self.tmp / "manual"
        ref_dir.mkdir()
        pred_dir.mkdir()
        ref = ref_dir / "all_codings.jsonl"
        pred = pred_dir / "partial_codings.jsonl"
        # Checksum original UTF-8 bytes including the BOM and distinct line endings.
        line = json.dumps(dict(self.comments[0], code="ASM")).encode()
        ref.write_bytes(b"\xef\xbb\xbf" + line + b"\r\n")
        pred.write_bytes(line + b"\n")
        api, manual = ref.with_name("corpus_run.json"), pred.with_name("corpus_run.json")
        api.write_text(json.dumps({"condition": {"model": "endpoint", "headers": "include",
                                                  "base_url": "unused"}, "papers": []}))
        manual.write_text(json.dumps({"mode": "manual", "model": "chat", "model_revision": "v2",
                                      "headers": "remove", "valid": False, "papers": []}))
        source.with_name("corpus_run.json").write_text("Unrelated to inventory inputs")
        result = validation.compare([ref], [pred], [source])
        inputs = result["inputs"]["files"]
        self.assertEqual(result["comparison"]["matches"], 1)
        self.assertEqual(inputs[str(source)], {"sha256": sha256(source.read_bytes()).hexdigest()})
        for path in (ref, pred):
            self.assertEqual(inputs[str(path)]["sha256"], sha256(path.read_bytes()).hexdigest())
        self.assertEqual(inputs[str(ref)]["corpus_run"], {"path": str(api), "sha256": sha256(api.read_bytes()).hexdigest(),
                                                          "model": "endpoint", "headers": "include"})
        self.assertEqual(inputs[str(pred)]["corpus_run"], {"path": str(manual), "sha256": sha256(manual.read_bytes()).hexdigest(),
                                                           "mode": "manual", "model": "chat", "model_revision": "v2",
                                                           "headers": "remove"})

    def test_compare_checks_merged_labels_but_not_partial_against_full_digest(self):
        labels = self.write("all_codings", [dict(row, code="ASM") for row in self.comments])
        partial = self.write("partial_codings", [dict(self.comments[0], code="ASM")])
        labels.with_name("corpus_run.json").write_text(json.dumps({
            "codings_sha256": sha256(labels.read_bytes()).hexdigest()
        }))
        validation.read_index(labels, {}, [])
        validation.read_index(partial, {}, [])
        labels.write_bytes(labels.read_bytes().replace(b'"ASM"', b'"CAL"', 1))
        with self.assertRaisesRegex(ValueError, "checksum"):
            validation.read_index(labels, {}, [])

    def test_section_reordering_rebinds_ids_and_must_not_score(self):
        source = {"paper_id": "journal", "title": "Example", "abstract": "The gain persisted.",
                  "reviews": [{"reviewer_id": "A", "sections": {"Methods": "Show the baseline.",
                             "Contribution": "A substantial advance."}}]}
        rows = normalize_sections(source)[3]
        reordered = normalize_sections(json.loads(json.dumps(source, sort_keys=True)))[3]
        self.assertEqual([validation.comment_key(r) for r in rows], [validation.comment_key(r) for r in reordered])
        self.assertNotEqual(rows[0]["comment_text"], reordered[0]["comment_text"])
        batch = self.write("all_codings", [dict({k: r[k] for k in validation.KEY}, code=act)
                                          for r, act in zip(rows, ("ASM", "CAL"))])
        sidecar = batch.with_name("corpus_run.json")
        sidecar.write_text(json.dumps({"segment_inventory_sha256": segment_inventory_sha256(rows),
                                      "papers": [{"paper_id": "journal", "num_comments": 2}]}))
        human = self.write("ratings", [dict(r, human_labels={"A": "ASM"}) for r in reordered])
        inventory = self.write("source", reordered)
        thin = self.write("ids-only", [{k: r[k] for k in validation.KEY} for r in reordered])
        for selected in (None, [inventory], [thin]):
            for partial in (False, True):
                with self.subTest(selected=selected, partial=partial), self.assertRaisesRegex(
                        ValueError, "Segment inventory fingerprint differs"):
                    validation.compare([human], [batch], selected, allow_partial=partial)
        # Human sheets carry the original wording even when no run provenance exists.
        sidecar.unlink()
        before = self.write("before", [dict(r, human_labels={"B": "CAL"}) for r in rows])
        with self.assertRaisesRegex(ValueError, "comment_(section|text) differs"):
            validation.compare([before, human], [batch])

    def test_fingerprints_across_conditions_and_explicit_subsets(self):
        rows = [dict(c, comment_text=f"text {i}", comment_section="Quality") for i, c in enumerate(self.comments)]
        digest = segment_inventory_sha256(rows)
        votes = [dict(c, code="CAL") for c in self.comments]
        partial = self.write("partial_codings", votes[:1])
        run = partial.with_name("corpus_run.json")
        run.write_text(json.dumps({"segment_inventory_sha256": digest, "papers": [
            {"paper_id": "alpha", "num_comments": 2}, {"paper_id": "beta", "num_comments": 1}]}))
        panel = self.write("final_consensus", votes)
        manifest = panel.with_name("manifest.json")
        manifest.write_text(json.dumps({"segment_inventory_sha256": digest, "segment_inventory_papers": ["alpha", "beta"]}))
        chosen = self.write("frozen", list(reversed(rows)))
        result = validation.compare([panel], [partial], [chosen], allow_partial=True)
        verification = result["inputs"]["segment_verification"]
        self.assertEqual(verification["inputs_matched_by_id_only"], [])
        checks = verification["inventory_fingerprints"]
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0]["compared_with"], "supplied comment inventory")
        self.assertEqual(set(checks[0]["sidecars"]), {str(manifest), str(run)})
        selection = self.write("subset", rows[:1])
        result = validation.compare([panel], [partial], [selection], allow_partial=True)
        self.assertEqual(result["coverage"]["scored_items"], 1)
        checks = result["inputs"]["segment_verification"]["inventory_fingerprints"]
        self.assertIsNone(checks[0]["compared_with"])
        self.assertEqual(checks[0]["row_check"], "incomplete scope")
        manifest.write_text(json.dumps({"segment_inventory_sha256": "f" * 64}))
        for selected in (None, [selection]):
            with self.subTest(selected=selected), self.assertRaisesRegex(ValueError, "fingerprints differ"):
                validation.compare([panel], [partial], selected, allow_partial=True)

    def test_text_drift_and_legacy_limited_context(self):
        actual = [dict(self.comments[0], comment_text="Same sentence.", comment_section="Review")]
        human = self.write("human", [dict(actual[0], human_labels={"J": "CAL"})])
        run = self.write("old", [dict(self.comments[0], code="CAL")])
        for field in validation.CONTEXT:
            wrong = self.write("wrong", [dict(actual[0], **{field: "Changed"})])
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field + " differs"):
                validation.compare([human], [run], [wrong], allow_partial=True)
        source = self.write("source", actual)
        checked = validation.compare([human], [run], [source])["inputs"]["segment_verification"]
        self.assertEqual(checked["inputs_matched_by_id_only"], [str(run)])
        self.assertEqual(checked["matching_row_fields_between_files"][str(human)], dict.fromkeys(validation.CONTEXT, 1))
        self.assertEqual(checked["inventory_fingerprints"], [])

    def test_paired_codes_and_undefined_statistics(self):
        ref = self.write("base", [dict(self.comments[0], code="ASM")])
        pred = self.write("other", [dict(self.comments[0], code="ASM")])
        result = validation.compare([ref], [pred])
        self.assertEqual(result["reference"]["kind"], "saved_codes")
        self.assertEqual(result["comparison"]["n"], 1)
        self.assertEqual(result["comparison"]["raw_agreement"], 1)
        self.assertIsNone(result["comparison"]["cohen_kappa"])
        self.assertEqual(result["comparison"]["kappa_undefined_reason"], "constant_marginals")
        self.assertNotIn("review_zero_cal", result["comparison"])
        keyed = self.write("keys", [self.comments[0]])
        described = validation.compare([ref], [pred], [keyed])["comparison"]
        self.assertEqual(described["by_section"]["sections"], {})
        self.assertEqual(described["by_section"]["unspecified"]["matched_comments"], 1)
        self.assertEqual(described["review_zero_cal"]["reference"], {"count": 1, "share": 1.0})
        for field in ("precision", "recall"):
            self.assertIsNone(result["comparison"]["cal"][field])
        empty = self.write("empty", [])
        result = validation.compare([ref], [empty], allow_partial=True)
        self.assertEqual(result["comparison"]["n"], 0)
        self.assertIsNone(result["comparison"]["raw_agreement"])
        self.assertEqual(result["comparison"]["kappa_undefined_reason"], "empty_sample")

    def test_human_sheet_csv_and_reviewer_prefix_normalization(self):
        human = self.tmp / "paper_alpha.csv"
        human.write_text("paper_id,comment_id,code,claim_relevant,standard_relevant,grounded,note\n"
                         "alpha,reader_x_W1,CAL,NA,NA,yes,\n", encoding="utf-8")
        row = dict(self.comments[0], comment_id="W1", code="CAL")
        prefixed = dict(row, reviewer_id="Reviewer_reader_x")
        pred = self.write("chat", [prefixed])
        self.assertEqual(validation.compare([human], [pred])["comparison"]["matches"], 1)
        comments = self.write("src", [dict(prefixed, comment_text="A question")])
        template = self.tmp / "sheet.jsonl"
        validation.write_template([comments], ["reader"], template)
        self.assertEqual(json.loads(template.read_text())["reviewer_id"], "Reviewer_reader_x")
        duplicates = self.write("both", [row, prefixed])
        with self.assertRaisesRegex(ValueError, "duplicate comment"):
            validation.compare([human], [duplicates], allow_partial=True)

    def test_explicit_partial_reports_missing_extra_blank_and_incomplete_votes(self):
        extra = dict(self.comments[0], paper_id="outside")
        ref = self.write("ref", [dict(self.comments[0], human_labels={"甲": "ASM", "B": ""}),
                                 dict(self.comments[1], human_labels={"甲": "CAL", "B": "CAL"})])
        pred = self.write("pred", [dict(self.comments[0], code="ASM"),
                                   dict(self.comments[1], code=None), dict(extra, code="FLAG")])
        with self.assertRaisesRegex(ValueError, "Incomplete coverage"):
            validation.compare([ref], [pred], [self.inventory])
        cov = validation.compare([ref], [pred], [self.inventory], allow_partial=True)["coverage"]
        self.assertEqual(cov["expected_items"], 3)
        self.assertEqual(cov["scored_items"], 1)
        self.assertEqual(cov["missing_reference_keys"], cov["missing_prediction_keys"])
        self.assertEqual(cov["missing_reference_keys"], [validation.comment_key(self.comments[2])])
        self.assertEqual(cov["extra_prediction_keys"], [validation.comment_key(extra)])
        self.assertEqual(cov["unrated_prediction_keys"], [validation.comment_key(self.comments[1])])
        self.assertEqual(cov["incomplete_rater_keys"], [validation.comment_key(self.comments[0])])

    def test_duplicates_and_invalid_labels_always_rejected(self):
        row = dict(self.comments[0], code="CAL")
        pred = self.write("pred", [row])
        votes = self.write("ballots", [dict(self.comments[0], human_labels={"Ann": "ASM"})])
        with self.assertRaisesRegex(ValueError, "duplicate rater"):
            validation.compare([votes, votes], [pred], allow_partial=True)
        with self.assertRaisesRegex(ValueError, "duplicate comment"):
            validation.compare([votes], [pred, pred], allow_partial=True)
        bad = self.write("bad", [dict(row, code="other")])
        with self.assertRaisesRegex(ValueError, "invalid Level-1"):
            validation.compare([votes], [bad], allow_partial=True)
        bad.write_text('{"paper_id":"p","comment_uid":"R_Q1","human_labels":{"x":"ASM","x":"CAL"}}\n')
        with self.assertRaisesRegex(ValueError, "repeated object key"):
            validation.compare([bad], [pred], allow_partial=True)

    def test_section_denominators_and_exclusion_of_reviews_with_any_missing_rating(self):
        # The last two reviews each appear all-ASM in the available pairs.
        # One has a missing human vote, the other has a missing predicted comment.
        rows = [
            ("p", "a", "S1", "Strength", "ASM", "ASM", "ASM"),
            ("p", "a", "W1", "Weakness", "ASM", "ASM", "CAL"),
            ("p", "b", "S1", "Strength", "CAL", "CAL", "ASM"),
            ("q", "a", "W1", "Weakness", "ASM", None, "ASM"),
            ("r", "a", "S1", "Strength", "ASM", "ASM", "ASM"),
            ("r", "a", "Q1", "Question", "CAL", "CAL", None),
        ]
        source, votes, predictions = [], [], []
        for pid, reviewer, comment, section, h1, h2, pred in rows:
            key = dict(paper_id=pid, reviewer_id=reviewer, comment_id=comment)
            source.append(dict(key, comment_section=section))
            votes.append(dict(key, human_labels={"first": h1, "second": h2}))
            if pred is not None:
                predictions.append(dict(key, code=pred))
        report = validation.compare([self.write("human", votes)], [self.write("run", predictions)],
                                    [self.write("source", source)], allow_partial=True)["comparison"]
        sections = report["by_section"]["sections"]
        self.assertEqual(sum(v["matched_comments"] for v in sections.values()), report["n"])
        self.assertEqual(sections["Strength"], {"matched_comments": 3, "reference_cal": {"count": 1, "share": 1/3},
                                                "prediction_cal": {"count": 0, "share": 0}})
        self.assertEqual(sections["Weakness"]["prediction_cal"], {"count": 1, "share": 0.5})
        self.assertEqual(sections["Question"]["reference_cal"], {"count": 0, "share": None})
        counts = report["review_zero_cal"]
        self.assertEqual((counts["inventory_reviews"], counts["complete_reviews"], counts["excluded_incomplete_reviews"]),
                         (4, 2, 2))
        for side in ("reference", "prediction"):
            self.assertEqual(counts[side], {"count": 1, "share": 0.5})

    def test_frozen_panel_comparisons_use_same_segments_and_human_mode(self):
        matrix = ROOT / "Data/dev/validation/labels.jsonl"
        comments = ROOT / "Data/dev/corpus/segmented_comments.jsonl"
        for name, kappa, matches in (("Open-weight panel", 0.633, 423), ("Frontier panel", 0.686, 430)):
            with self.subTest(panel=name):
                result = validation.compare([matrix], [matrix], [comments], saved_panel=name)
                self.assertEqual(result["coverage"]["scored_items"], 470)
                self.assertEqual(result["reference"]["tied_modes"], 1)
                self.assertEqual(round(result["reference"]["fleiss_complete_roster"]["kappa"], 3), 0.551)
                self.assertEqual(round(result["comparison"]["cohen_kappa"], 3), kappa)
                self.assertEqual(result["comparison"]["matches"], matches)
                sections = result["comparison"]["by_section"]["sections"]
                self.assertEqual(sum(s["matched_comments"] for s in sections.values()), 470)
                self.assertEqual(result["comparison"]["review_zero_cal"]["complete_reviews"], 47)


if __name__ == "__main__":
    unittest.main()
