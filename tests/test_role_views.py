import json
from pathlib import Path
import shutil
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


@unittest.skipUnless(shutil.which("node"), "Node.js runs the embedded role-view script offline")
class RoleViewScriptTest(unittest.TestCase):
    def check_view(self, paper, checks):
        page = render(paper)
        script = page.split("<script>", 1)[1].split("</script>", 1)[0]
        # Run the actual page script with only the DOM methods it needs for these checks.
        setup = """
            "use strict";
            const assert = require("assert").strict;
            const elements = {};
            const document = {
              getElementById(id) {
                return elements[id] ??= {setAttribute(){}, querySelector(){}, querySelectorAll(){return [];}};
              },
              querySelectorAll(){return [];}
            };
            const plain = html => html.replace(/<[^>]*>/g, "");
        """
        setup += "document.getElementById('records').textContent = " + json.dumps(json.dumps(records(page))) + ";"
        run = subprocess.run(["node"], input=setup + script + checks, text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_review_with_only_a_tie_broken_cal(self):
        self.check_view(load_paper("2ius36JQUJ"), """
            reviewer = reviewers.indexOf("Reviewer_1Cy2");
            const review = group(reviewers[reviewer]);
            const tied = review.find(row => row.comment_id === "S3");
            assert.deepEqual(tied.votes, ["CAL", "FLAG", "ASM"]);
            assert.equal(act(tied), "Open");
            assert.ok(plain(evidence(tied)).includes("Saved act · CAL (tie-break by model order)"));
            assert.equal(total(review, "CAL"), 0);
            assert.ok(overview().includes("No comment has a CAL majority."));
            own[rows.indexOf(tied)].link = {reply:"A response"};
            comparing = true;
            compareReplies();
            assert.ok(plain($("pairs").innerHTML).includes("Saved act · CAL (tie-break by model order)"));
            role = "reviewer";
            assert.ok(overview().includes("No comment has a CAL majority."));
            const missing = {...tied, code:null, votes:[null, null, null], fields:{}};
            const one = {...tied, votes:["CAL", null, null]};
            const two = {...tied, votes:["CAL", "CAL", null]};
            for (const row of [tied, missing, one, two]) {
              assert.ok(filters["Split or missing act votes"](row));
              assert.equal(evidence(row).includes("Saved act"), row === tied);
            }
            assert.equal(act(two), "CAL");
        """)

    def test_panel_no_no_is_visible_but_cannot_be_confirmed(self):
        paper = load_paper("0kZKtWleMS")
        row = next(r for r in paper["comments"]
                   if (r["reviewer_id"], r["comment_id"]) == ("Reviewer_nyqo", "W2"))
        self.check_view(dict(paper, comments=[row]), """
            const row = rows[0];
            assert.ok(evidence(row).includes("Unanimous act vote (3/3)"));
            assert.equal(filters["Split or missing act votes"](row), false);
            const inputs = Object.entries(row.fields).map(([attr, field]) => ({
              dataset:{attr}, value:field.value, focus(){document.activeElement = this;},
              setAttribute(key,value){this[key] = value;}, removeAttribute(key){delete this[key];}
            }));
            $("act").value = act(row);
            $("attrs").querySelectorAll = () => inputs;
            $("apply").onclick();
            assert.ok($("reading-error").textContent.includes("P1 and P2 cannot both be no"));
            assert.equal(document.activeElement, inputs[0]);
            assert.ok(inputs.every(field => field["aria-invalid"] === "true"));
            assert.equal(own[0].reading, undefined);
            inputs[0].value = "unresolved";
            $("attrs").onchange();
            assert.equal($("reading-error").textContent, "");
            assert.ok(inputs.every(field => !field["aria-invalid"]));
            $("apply").onclick();
            assert.equal(own[0].reading.claim_relevant, "unresolved");
            inputs[0].value = "no";
            $("apply").onclick();
            assert.equal(own[0].reading.claim_relevant, "unresolved");
            assert.deepEqual(fieldValues(row), {claim_relevant:"no", standard_relevant:"no"});
        """)

    def test_single_model_does_not_use_panel_language(self):
        paper = load_paper(CASE_PAPER)
        row = next(r for r in paper["comments"] if r["code"] == "ASM")
        self.check_view(dict(paper, coding_source="chat", models=["Chat"], comments=[dict(row, votes=["ASM"])]), """
            assert.equal(act(rows[0]), "ASM");
            assert.ok(evidence(rows[0]).includes("Provisional · Chat"));
            assert.ok(!overview().includes("majority"));
            assert.ok(!filters["Split or missing act votes"]);
            role = "reviewer";
            assert.ok(overview().includes("No CAL is marked here."));
        """)


if __name__ == "__main__":
    unittest.main()
