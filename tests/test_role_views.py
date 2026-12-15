import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.role_views import CASE_PAPER, load_paper, render, role_payload


def records(page):
    start = '<script type="application/json" id="records">'
    return json.loads(page.split(start, 1)[1].split("</script>", 1)[0])


class RoleViewsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paper = load_paper(CASE_PAPER)

    def test_appendix_g_includes_only_the_two_hand_linked_replies(self):
        data = records(render(self.paper, study=True))
        linked = {(row["reviewer_id"], row["comment_id"]): row for row in data["comments"] if "link" in row}
        self.assertEqual(set(linked), {("Reviewer_LnWH", "W1"), ("Reviewer_LnWH", "W7")})
        w1, w7 = linked["Reviewer_LnWH", "W1"], linked["Reviewer_LnWH", "W7"]
        self.assertEqual(data["discussion"]["forum"], "https://openreview.net/forum?id=v2oYZJ7Exo")
        self.assertIn("disavowed an unrelated third-party comment", data["discussion"]["context"])
        self.assertEqual((w1["link"]["id"], w1["link"]["resolution"]), ("R1", "Scope clarified"))
        self.assertEqual((w7["link"]["id"], w7["link"]["resolution"]), ("R5", "Partial"))
        for row in (w1, w7):
            self.assertIn(row["link"]["excerpt"], row["comment_text"])
            self.assertEqual(row["votes"], ["ASM", "CAL", "CAL"])
        self.assertIn("benchmark", w7["link"]["reading"])
        self.assertEqual(w1["link"]["strategy"], "CLARIFY")
        self.assertNotIn("CLARIFY", data["menus"]["CAL"])
        self.assertEqual(w7["link"]["strategy"], "DEFEND")
        self.assertEqual(w7["fields"]["grounded"], dict(value="unresolved", yes=1, no=1, eligible=2))
        # A custom experiment can have the same paper ID without those response links.
        custom = records(render(self.paper))
        self.assertFalse(custom["case"])
        self.assertTrue(all("link" not in row for row in custom["comments"]))
        self.assertNotIn("discussion", custom)

    def test_figure_5_profile_and_unresolved_grounding(self):
        rows = records(render(self.paper, study=True))["comments"]
        counts = {}
        unresolved = set()
        for reviewer in {r["reviewer_id"] for r in rows}:
            items = [r for r in rows if r["reviewer_id"] == reviewer]
            grounds = [r["fields"]["grounded"]["value"] for r in items if r["code"] == "CAL"]
            counts[reviewer] = (items[0]["score"], *(sum(r["code"] == act for r in items)
                               for act in ("ASM", "CAL", "FLAG")),
                               *(grounds.count(v) for v in ("yes", "no", "unresolved")))
            for r in items:
                g = r["fields"].get("grounded")
                if g and g["value"] == "unresolved":
                    self.assertEqual((g["yes"], g["no"], g["eligible"]), (1, 1, 2))
                    unresolved.add((reviewer, r["comment_id"]))
        self.assertEqual(counts, {
            "Reviewer_G88g": (8, 8, 3, 0, 0, 2, 1),
            "Reviewer_4Vi5": (6, 4, 1, 0, 0, 1, 0),
            "Reviewer_DEPu": (4, 12, 0, 0, 0, 0, 0),
            "Reviewer_LnWH": (2, 8, 4, 0, 1, 2, 1),
        })
        self.assertEqual(unresolved, {("Reviewer_LnWH", "W7"), ("Reviewer_G88g", "S2")})

    def test_discussion_stays_with_the_original_study_comments(self):
        data = role_payload(self.paper, study=True)
        for other in (dict(data, paper_id="another"), dict(data, coding_source="manual")):
            result = role_payload(other, study=True)
            self.assertFalse(result["case"])
            self.assertNotIn("discussion", result)
            self.assertFalse(any("link" in r for r in result["comments"]))
        next(row for row in data["comments"] if "link" in row)["comment_text"] = "Different source."
        with self.assertRaisesRegex(ValueError, "excerpt"):
            role_payload(data, study=True)

    def test_default_menus_match_appendix_f(self):
        menus = role_payload(self.paper, study=True)["menus"]
        self.assertEqual(menus["CAL"], ["LEVERAGE", "DEFEND", "CONCEDE"])
        self.assertEqual(menus["FLAG"], [])
        self.assertEqual(menus["ASM-no-no"], [])
        self.assertEqual(menus["ASM-yes-no"], menus["CAL"] + ["CLARIFY"])
        self.assertEqual(menus["ASM-no-yes"], menus["ASM-yes-no"] + ["ACCEPT"])
        self.assertEqual(menus["ASM-yes-yes"], menus["ASM-no-yes"])

    def test_review_text_is_literal_data(self):
        text = "</script><b>untrusted & quoted</b>\nA \u2028 B"
        paper = dict(self.paper, title=text, comments=[dict(self.paper["comments"][0], comment_text=text)])
        page = render(paper)
        self.assertNotIn("</script><b>", page)
        self.assertEqual(records(page)["comments"][0]["comment_text"], text)
        self.assertEqual(records(page)["title"], text)

    def test_study_example_creates_a_new_file_only(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "out/discussion.html"
            args = [sys.executable, "-B", str(ROOT/"scripts/role_views.py"), CASE_PAPER, "--output", str(dest)]
            subprocess.run(args, check=True, capture_output=True)
            original = dest.read_bytes()
            self.assertEqual(len(records(original.decode())["comments"]), 40)
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(dest.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
