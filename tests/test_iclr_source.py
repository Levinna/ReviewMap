import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import iclr_source as src


def paper(year, identifier="p", **extra):
    return dict(id=identifier, forum=identifier, invitation=src.profile_for_year(year).invitation,
                readers=["everyone"], content={"title": "Test"}, **extra)


def review(year, identifier="r", forum="p", invite=None):
    venue = src.profile_for_year(year).venue_id
    return {"id": identifier, "forum": forum, "replyto": forum, "readers": ["everyone"],
            "invitation": invite or venue + "/Submission1/-/Official_Review",
            "content": {"strengths": "Explicit assessment."}}


class SourceTest(unittest.TestCase):
    def test_public_projection(self):
        p = paper(2024)
        p["content"].update({"authors": {"value": ["HIDDEN"]}, "abstract": {"value": "HIDDEN", "readers": ["chairs"]}})
        r = review(2024)
        r["signatures"] = ["HIDDEN"]
        r["content"].update({"weaknesses": {"value": "HIDDEN", "nonreaders": ["users"]},
                             "extra_diagnostic": {"value": "HIDDEN"}, "confidence": {"value": 3}})
        private, missing, wrong, discussion, deleted = [dict(r, id=str(i)) for i in range(5)]
        private["readers"] = ["chairs"]
        missing.pop("readers")
        wrong["replyto"] = "another"
        discussion["invitation"] = discussion["invitation"].replace("Official_Review", "Official_Comment")
        deleted["ddate"] = 100
        result, = src.iter_forums(2024, records=[{"note": p, "replies": [r, private, missing, wrong, discussion, deleted]}])
        self.assertNotIn("HIDDEN", json.dumps(result))
        self.assertEqual(result["content"], {"title": "Test"})
        saved, = result["details"]["directReplies"]
        self.assertEqual(saved["details"]["unmappedFields"], ["extra_diagnostic"])
        self.assertEqual(saved["content"]["confidence"], {"value": 3})

    def test_legacy_invitation_track_and_signature(self):
        for year in [2013, 2014]:
            p = paper(year)
            p["content"]["decision"] = "conferenceOral-iclr2013-conference"
            anon = dict(review(year, invite=src.EARLY_INVITATION[year]), signatures=["Anonymous Reviewer cd55"])
            public = dict(anon, id="other", signatures=["Named Public Commenter"])
            reply = dict(anon, id="reply", invitation=src.EARLY_INVITATION[year].replace("review", "reply"))
            results = list(src.iter_forums(year, records=[{"note": p, "replies": [anon, public, reply]}]))
            self.assertEqual(len(results), 1)
            exported, = results[0]["details"]["directReplies"]
            self.assertEqual(exported["id"], "r")
            self.assertTrue(src.is_official_review(year, exported))
        for decision in ["reject", "conferencePoster-iclr2013-workshop", ""]:
            p = paper(2013)
            p["content"]["decision"] = decision
            self.assertEqual(list(src.iter_forums(2013, records=[p])), [])
        for year in (2015, 2016):
            with self.assertRaises(src.YearUnavailable):
                list(src.iter_forums(year))

    def test_2017_official_vs_public_and_meta(self):
        prefix = src.profile_for_year(2017).venue_id + "/-/paper1/"
        for role in ("meta/review", "public/review", "official/comment"):
            self.assertFalse(src.is_official_review(2017, review(2017, invite=prefix + role)))
        self.assertTrue(src.is_official_review(2017, review(2017, invite=prefix + "official/review")))

    def test_flat_export_replies_before_and_after_root(self):
        p = paper(2024)
        first, second = review(2024, "first"), review(2024, "second")
        p["details"] = {"directReplies": [second]}
        wrong_venue = paper(2025, "other")
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "raw.jsonl"
            file.write_text("\n".join(map(json.dumps, [{"notes": [first]}, p, wrong_venue, second])))
            result, = src.iter_forums(2024, notes_file=file)
        self.assertEqual([n["id"] for n in result["details"]["directReplies"]], ["first", "second"])

    def test_paginate_and_fetch_thread_if_details_omitted(self):
        for year in (2022, 2024):
            calls = []
            def fetch(params):
                calls.append(dict(params))
                if "forum" in params:
                    return [review(year, forum=params["forum"])]
                if "after" in params or "offset" in params:
                    return []
                return [paper(year, str(i)) for i in range(50)]
            with patch.object(src, "_anonymous_fetch", return_value=fetch):
                results = list(src.iter_forums(year))
            self.assertEqual(len(results), 50)
            self.assertEqual(sum(len(r["details"]["directReplies"]) for r in results), 50)
            if year == 2022:
                self.assertEqual(calls[-1]["offset"], 50)
            else:
                self.assertEqual(calls[-1]["after"], "49")

    def test_limit_stops_before_next_fetch(self):
        p = paper(2026, details={"directReplies": []})
        with patch.object(src, "_anonymous_fetch", return_value=lambda params: [p]) as factory:
            result, = src.iter_forums(2026, limit=1)
        factory.assert_called_once()
        self.assertEqual(result["details"]["directReplies"], [])


if __name__ == "__main__":
    unittest.main()
