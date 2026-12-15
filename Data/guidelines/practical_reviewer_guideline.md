# How to Write a Good Paper Review

## A Practical Guideline for Peer Reviewers

---

## 1. Before You Write: Reading the Paper

A review is a response to what the paper actually says, not to what you wish it said. Before writing anything, identify the following:

- **What does the paper claim?** Read the abstract, introduction, and conclusion carefully. List the specific claims the authors make — about novelty, performance, generality, efficiency, or any other property.
- **What evidence does the paper provide?** For each claim, identify the corresponding evidence: experiments, proofs, ablations, visualizations, or theoretical arguments.
- **What is the closest prior work?** Identify the most similar existing work. Understanding how the paper positions itself relative to this work is often the key to evaluating its contribution.

Take notes on these three points before you start writing. They will form the backbone of your review.

---

## 2. The Review Process: A Step-by-Step Workflow

Reviewing is not a single act of reading and reacting. It is a structured process that requires preparation. The workflow below recommends independent reading and judgment, with optional AI assistance for preparation and verification where venue policy permits it.

### Before you begin: Check the venue's AI policy

LLM policies vary across venues and change over time. Before starting your review, check the venue's current policy, including its confidentiality requirements. Use AI assistance only where that policy permits it. **Your venue's policy always takes precedence.**

### Phase 1: Preparation (Optional AI assistance where permitted)

**Step 1. Read the abstract and decide whether to accept the review.**
Assess whether the paper falls within your area of competence. If you cannot evaluate the core claims, it is better to decline than to write a low-confidence review.

**Step 2. Build your reference landscape.**
List the related works cited in the paper, ranked by relevance to the paper's main claims. Where venue policy permits, AI tools can help search for additional recent works the paper may have missed. This helps you identify missing references and situate the paper within the current state of the art.

**Step 3. Familiarize yourself with key references.**
If there are important prior works you haven't read, familiarize yourself with their main contributions, optionally using AI assistance where permitted. This background knowledge is essential for evaluating the paper's novelty claims.

**Step 4. Prepare comparison points.**
Based on your reference list, organize the key comparison points, optionally using AI assistance where permitted: what does each related work do differently, what claims overlap, and where the proposed method should be positioned. This preparation makes your subsequent reading much more efficient.

### Phase 2: Reading the Paper (Independent reading)

**Step 5. Read the paper yourself, with your prepared comparison points.**
This workflow recommends reading the paper independently and forming your own assessment. There are two considerations:

1. **Policy and confidentiality:** Any use of AI must comply with the venue's current rules for handling the paper and review materials.
2. **Cognitive:** An AI summary or analysis can shape your interpretation before you form your own judgment. Independent reading helps reviewers assess support for the paper's claims and scholarly standards, then judge the contribution's significance.

Read with your comparison points in hand. Mark where the paper's claims align with or diverge from the evidence.

### Phase 3: Post-Reading Verification (Optional AI assistance where permitted)

**Step 6. Check for additional missing references.**
After reading, you may notice gaps in the related work that you didn't anticipate. Where venue policy permits, you can use AI to search for specific works, because your understanding of the paper allows you to make precise queries.

### Phase 4: Writing and Finalizing (Your own writing, with optional AI polish)

**Step 7. Write the review in your own words.**
The review must be your own intellectual work. Do not ask AI to draft or rewrite your review.

**Step 8. Optionally use AI for final polish.**
After writing, and where venue policy permits, you may use AI to check grammar and clarity, consistency between your comments and your score, and unintentional tone issues. The judgments, arguments, and structure must already be yours. Review any suggested changes yourself before using them.

**Step 9. Submit.**

### Summary of AI Assistance in This Workflow

| Step | Recommended AI use | Reason |
|------|:---:|--------|
| Reference search & landscape building | Optional* | Identify relevant sources |
| Background reading of prior works | Optional* | Prepare background knowledge |
| Organizing comparison points | Optional* | Prepare comparison points |
| Reading the paper under review | Independent reading | Independence of judgment |
| Post-reading targeted searches | Optional* | Precise queries based on your reading |
| Writing the review | Your own writing | Must be your own analysis |
| Final polish (tone, grammar, consistency) | Optional* | Check an already written review |

*\*All optional AI assistance is subject to the venue's current policy and confidentiality requirements.*

---

## 3. Structure of a Review

A well-structured review helps both the authors and other reviewers (including the Area Chair) understand your assessment. Use the following structure:

### 3.1 Summary (1 paragraph)
Briefly describe what the paper does in your own words. This demonstrates that you understood the paper and gives the authors confidence that your subsequent comments are based on a correct reading.

- State the problem being addressed
- Describe the proposed approach at a high level
- Mention the key results

**Tip:** If you cannot write a clear summary, you may need to re-read the paper. Do not review a paper you do not understand.

### 3.2 Strengths (2–5 points)
Identify what the paper does well. Be specific — tie each strength to a concrete aspect of the paper. The following examples illustrate the difference between vague and specific strengths:

- Bad: *"The experiments are thorough."*
- Good: *"The ablation study in Table 3 effectively isolates the contribution of each component across three datasets."*
- Good: *"The paper provides a framework that unifies [field A] and [field B], two previously disparate research areas."*
- Good: *"The proposed algorithm achieves linear sample complexity in the observed dimensions, compared to the cubic scaling of existing methods."*
- Good: *"This paper formulates a novel problem and clearly shows that it is of interest to the community because [brief explanation]."*

Why this matters: Strengths show the authors (and the AC) that you engaged with the work seriously. They also help the authors understand what to preserve in a revision. A review with no strengths signals that you may not have read the paper carefully. As the ICML reviewer guidelines note: even if a paper primarily combines existing ideas, try to find at least one contribution and then comment on its significance — do not simply write "This paper did not contribute any new ideas."

### 3.3 Weaknesses (Major and Minor)
Separate your concerns by severity:

- **Major:** Issues that affect the validity of the paper's core claims. These are problems that, if unresolved, would prevent acceptance.
- **Minor:** Presentation issues, missing details, or secondary concerns that do not undermine the main contribution.

This separation helps authors prioritize their revision and helps the AC weigh your concerns appropriately. Mixing a typo with a fundamental flaw in the same list makes both harder to evaluate.

When writing weaknesses, be specific about *why* each issue matters:

- Bad: *"The comparison with prior work is insufficient."*
- Good: *"The paper cites Method X [Ref 15] as the closest prior work but does not include it in the quantitative comparison (Table 2). Since Method X addresses the same setting with a different approach, this comparison is necessary to establish the claimed improvement."*

### 3.4 Questions to Authors
List specific questions you would like the authors to address. Frame them as genuine questions, not rhetorical attacks.

- Bad: *"Why was the obvious baseline Method X not included?"*
- Good: *"Table 2 shows that Method X was not compared. Could the authors clarify why this baseline was excluded?"*

### 3.5 Suggestions for Improvement (Optional but Recommended)
Actionable suggestions that would strengthen the paper. Where possible, distinguish between essential changes and optional improvements.

### 3.6 Minor Issues
Typos, formatting, notation inconsistencies. Keep these brief.

---

## 4. Two Core Principles for Evaluating a Paper

A review answers two questions about a paper. These two questions, together, cover virtually everything a reviewer needs to *assess* about a paper — that is, to evaluate verifiably, before making any subjective value judgment about novelty or significance.

The review process has two stages:

1. **Assessment (this section):** Assess what the paper did and how it did it, using Principles 1 and 2.
2. **Calibration (Section 5):** Based on your assessments, make subjective value judgments about novelty, significance, and overall recommendation.

This ordering is not arbitrary — it is logical. You cannot judge whether a contribution is novel without first identifying what the paper claims (Principle 1, Step 1). You cannot judge whether a contribution is significant without first confirming that the claims are supported by evidence. Complete your assessment before moving to calibration.

**A note on terminology:** Both stages involve evaluative reasoning — assessing whether evidence supports a claim (Principle 1) or whether writing meets scholarly standards (Principle 2) is not passive note-taking. We distinguish the two stages because P1/P2 assessments are **verifiable** — another reviewer looking at the same paper could confirm or refute them — while calibration judgments (novelty, significance) are **inherently subjective** — two competent reviewers may legitimately disagree.

### Principle 1: Claim–Evidence Alignment

*"Does this paper sufficiently support what it claims?"*

This principle evaluates the paper on its own terms. The authors set the bar by making specific claims — about novelty, performance, generality, efficiency, or other properties — and the reviewer checks whether the evidence meets that bar.

**How to apply this principle:**

**Step 1. Identify each claim.** Papers make claims at multiple levels: the title, abstract, introduction, method section, and conclusion. A "claim" is any property or attribute the paper explicitly asserts — this includes not only empirical results (e.g., "achieves state-of-the-art performance") but also descriptive assertions about the work's scope, coverage, design, or compliance (e.g., "the data are under permissive licenses," "the dataset covers a wide variety of languages"). If the paper states it, it is a claim that you can evaluate. Pay attention to strong words like "novel," "first," "paradigm shift," "state-of-the-art," "robust," or "generalizable," but also to quieter assertions that may be equally important to the paper's contribution.

**Step 2. Find the corresponding evidence.** For each claim, ask: *Where in the paper is this demonstrated?* Evidence can take many forms: quantitative results, ablation studies, theoretical proofs, visualizations, or qualitative analysis.

**Step 3. Assess the gap.** There are several common patterns:

| Pattern | What it looks like | What to write |
|---------|-------------------|---------------|
| Claim is well-supported | Strong experiments match the stated contribution | Acknowledge this as a strength |
| Claim is overclaimed | Results are decent but framing is too strong | Point out the specific mismatch |
| Evidence exists but is incomplete | Ablation is done but missing a key comparison | Request the specific missing experiment |
| No evidence for a claim | A property is stated but never tested | Flag this clearly as a major concern |
| Evidence contradicts the claim | Numbers in a table conflict with text claims | Point this out precisely with references |

**Key point:** When the gap is large, the issue is major. When the gap is small, the issue is minor. Scale your concern to the size of the gap.

### Principle 2: Scholarly Standard Assessment

*"Does this paper meet the standards that apply regardless of what it claims?"*

Some qualities are expected of every academic paper, whether or not the authors explicitly address them. A paper might perfectly support all of its claims (passing Principle 1) yet still fall short on standards that the scholarly community requires by default. This principle catches what Principle 1 cannot — the things the paper should have done but never promised to do.

**Key areas to assess:**

**Reproducibility.** Can another researcher reproduce these results? Are the code, data, hyperparameters, and experimental setup described in sufficient detail? This is expected of all empirical work, even when the authors make no explicit reproducibility claim.

**Ethical considerations.** Has the paper addressed potential negative societal impacts, data collection ethics, or bias in the method or data? Some venues require an explicit ethics statement; even when not required, the absence of any consideration may be a concern if the work has clear ethical implications.

**Fair treatment of prior work.** Does the paper cite and compare against relevant prior work accurately and fairly? Misrepresenting or ignoring closely related work is a scholarly standard violation, not merely a missing claim. This is distinct from Principle 1: even if the paper never claims to be "better than Method X," failing to acknowledge Method X when it addresses the same problem is a problem.

**Honest acknowledgment of limitations.** Does the paper discuss the limitations of its approach? A paper that presents only strengths without acknowledging weaknesses may mislead readers, regardless of whether the authors explicitly claim completeness.

**Writing quality.** Is the paper clearly written, logically structured, and at the expected standard for the venue? Poor writing is not a claim-evidence issue — it is a baseline quality issue that affects every reader's ability to evaluate the work.

### How the two principles work together

In practice, most review comments fall naturally under one principle or the other, and some fall under both. For example:

- *"The paper claims state-of-the-art performance but does not compare with Method X"* → **Principle 1** (claim without sufficient evidence) **and Principle 2** (unfair treatment of prior work)
- *"The proposed loss function is claimed to be frequency-selective, but by Parseval's theorem it is equivalent to spatial MSE"* → **Principle 1** (evidence contradicts the claim)
- *"No code or hyperparameters are provided, making it difficult to reproduce the results"* → **Principle 2** (scholarly standard, regardless of claims)
- *"The method is applied to medical imaging but no discussion of potential biases or failure modes is included"* → **Principle 2** (ethical consideration)
- *"The paper claims robustness across diverse domains but only evaluates on one narrow dataset"* → **Principle 1** (claim-evidence gap)

When writing your review, you do not need to label each comment as Principle 1 or Principle 2. The two principles are a thinking tool, not a formatting requirement. Their purpose is to ensure you ask both questions: *Does this paper support what it says?* and *Does this paper meet the standards it doesn't mention?*

---

## 5. Calibrating Your Judgment

After completing your assessment (Principles 1 and 2), you make subjective value judgments about the paper's contribution. These judgments should be **grounded in your assessments** — when you state a value judgment, explicitly cite the P1 or P2 assessment that supports it.

### 5.1 Novelty

*"Is this contribution new relative to existing knowledge?"*

Assess whether the paper's core contribution — the combination of problem, approach, and findings — has been done before. This requires your knowledge of the field, which is why it is a subjective value judgment rather than a verifiable assessment.

**Ground your judgment.** When you conclude that novelty is high or low, state what P1 or P2 assessment leads you to that conclusion:

- Good: *"This is, to my knowledge, the first work to combine X with Y (novelty is high)."*
- Good: *"Method Z [Ref 12] already addresses the same problem with a similar approach, which limits the novelty of this submission."*
- Bad: *"The novelty is limited."* (No supporting assessment cited — the reader cannot evaluate your reasoning.)

### 5.2 Significance

*"Does this contribution meaningfully advance the field or community?"*

A paper can be novel but insignificant (first solution to a trivial problem) or significant but not novel (large-scale validation of a known technique). Significance includes venue-relative impact — "Is this contribution important enough for *this* venue and *this* community?"

**Ground your judgment.** As with novelty, state the P1 or P2 assessment behind your value judgment:

- Good: *"The 23-point F1 improvement on this benchmark suggests the method could substantially impact the field (high significance)."*
- Good: *"While the framework is clean, the practical impact is unclear since existing reviewer guidelines already cover most of these points (limited significance for this venue)."*
- Bad: *"This is an incremental contribution."* (No supporting assessment cited.)

### 5.3 Confidence

Be honest about your confidence level. It is better to say "I am not an expert in this specific sub-area" than to give overconfident assessments on topics outside your expertise. A wrong assessment with high confidence is worse than a correct one with moderate confidence.

### 5.4 Severity of Language

Match the strength of your language to the strength of your evidence.

- If you have a mathematical proof that a claim is wrong (e.g., two losses are equivalent by a known theorem), you can state this directly.
- If you suspect a problem but cannot verify it, frame it as a question or a request for clarification.
- If the issue is a matter of taste or convention, acknowledge that reasonable people may disagree.

### 5.5 Overall Recommendation

Your overall recommendation should follow from your assessments and value judgments, not precede them. A common mistake is deciding "accept" or "reject" early and then writing the review to justify that decision. Instead:

1. Complete Principle 1 and Principle 2 assessment.
2. Form your novelty and significance judgments based on those assessments.
3. *Then* decide your overall recommendation.

If your recommendation conflicts with your stated assessments — for example, you listed no major weaknesses but recommend rejection, or you identified fatal flaws but recommend acceptance — revisit your assessment for consistency.

---

## 6. Common Mistakes in Reviewing

### 6.1 Reviewing the paper you wanted, not the paper you got
If a paper proposes a new task, evaluate it as a task-definition paper. Do not criticize it for lacking the same depth of experiments as a methods paper. Conversely, if a paper claims to introduce a novel method, it must demonstrate why the method is novel.

### 6.2 Penalizing novelty and simplicity
Novel and interdisciplinary works are often easy to criticize, because the assumptions they make and the models they use are not yet widely accepted by the community. However, such work may be of high importance for the progress of the field in the long run. As the ICML reviewer guidelines warn: "please try to be aware of this bias, and avoid dismissive criticism."

A related trap is rejecting work because the idea seems "too simple." Simplicity is difficult, and the best ideas are often those that seem straightforward only in retrospect. Before dismissing a simple approach, ask yourself: has this specific combination actually been tried before? If you cannot find a prior work that does the same thing, the simplicity itself may be the contribution.

### 6.3 Using common sentiments without evidence
Certain phrases appear frequently in reviews but are only valid when backed by specific evidence. These are value judgments without grounding in P1/P2 assessments (see Section 4 and 5). If you find yourself writing any of the following, stop and check whether you have provided concrete support:

- *"This work is not new."* — Have you cited the specific prior work that already does this? A feeling or hunch is not sufficient. If you cannot find an existing paper, product, or public implementation to back up your claim, you may be wrong. (This is an ungrounded novelty judgment — ground it by citing the prior work.)
- *"This work is not enough."* — Have you clearly stated what additional contribution would be needed, and why the current contribution falls short of the venue's standards? (This is an ungrounded significance judgment — ground it by specifying the gap.)
- *"There is no [X] experiment."* — Is the missing experiment necessary to assess a specific claim or a relevant scholarly standard, or are you applying a generic template of what papers "should" include? Not every paper needs a user study, an ablation, or a comparison with a specific method. Tie the request to a claim (Principle 1) or a relevant standard (Principle 2).

### 6.4 Listing problems without acknowledging strengths
Every published paper has weaknesses, and most rejected papers have strengths. A balanced review identifies both. If you cannot find any strengths, consider whether you may have misunderstood the paper's goals.

### 6.5 Confusing "I don't know this" with "this is wrong"
If you are unfamiliar with a technique or reference, do not assume it is incorrect. Either look it up, or state that you cannot evaluate this particular aspect.

### 6.6 Demanding experiments without a specific justification
Additional experiments should help assess a specific claim or a relevant scholarly standard. "More experiments" is not a useful suggestion. "An ablation comparing X vs. Y would clarify whether the improvement comes from component A or B" is.

### 6.7 Using dismissive language
The authors spent significant effort on their work — typically far more time than you spent reading it. Respect this effort in your language, even when your assessment is negative. This is not about being soft; it is about being professional.

- Avoid: *"This is trivial / This is just engineering / This is well-known"*
- Prefer: *"The technical contribution is primarily in system design rather than in novel algorithms"*
- Avoid: *"The authors failed to..."*
- Prefer: *"The paper does not currently include..."*

The content of your criticism can be just as direct; only the framing changes. Strong criticism with respectful language is more persuasive than mild criticism with dismissive language.

---

## 7. A Checklist Before Submitting Your Review

Use this checklist to verify your review is complete and fair:

- [ ] **Comprehension:** Does my summary accurately reflect what the paper does?
- [ ] **Balance:** Have I identified both strengths and weaknesses?
- [ ] **Specificity:** Is every weakness tied to a specific section, table, equation, or claim in the paper?
- [ ] **Proportionality:** Are my major concerns truly major? Are minor issues kept minor?
- [ ] **Actionability:** Would the authors know how to improve their paper based on my review?
- [ ] **Grounded value judgments:** When I state a novelty or significance judgment, have I cited the specific P1 or P2 assessment that supports it?
- [ ] **Assessment before judgment:** Did I complete my P1 and P2 assessment before forming my overall recommendation?
- [ ] **Tone:** Would I be comfortable receiving this review for my own paper?
- [ ] **Consistency:** Does my rating match the severity of the issues I raised?
- [ ] **Confidence:** Does my confidence score honestly reflect my expertise on this topic?

---

## 8. The Reviewer's Responsibility

Peer review is an act of professional responsibility. A good review serves three audiences:

- **The authors:** by providing specific, actionable feedback that helps them improve their work, whether or not the paper is accepted.
- **The community:** by helping maintain the quality standards of the venue through fair and evidence-based evaluation.
- **Future readers:** by ensuring that published work has been rigorously vetted.

Writing a thoughtful review takes time. But the authors of the paper you are reviewing invested far more time in writing it. Matching their effort with careful reading and honest, constructive feedback is the foundation of a healthy academic community.

### Examples of responsible-reviewing policies (2025–2026)

The following dated examples illustrate enforcement mechanisms for review quality. Consult the venue's current guidance for the policy that applies to your review:

- **ICML 2026** introduced a two-policy framework: reviewers chose either a conservative policy (no LLM use) or a permissive policy (LLM allowed for understanding and polishing, but not for generating judgments). 497 papers were desk-rejected after their reciprocal reviewers were detected violating Policy A.
- **CVPR 2026** classifies LLM-generated reviews, unreasonably short reviews, and reviews with demonstrable factual errors as "highly irresponsible," and states that reviewers whose reviews are flagged may face desk rejection of their own papers at the discretion of the Program Chairs.
- **NeurIPS 2025** withholds reviews on a reviewer's own papers if they fail to submit their assigned reviews on time, and reserves desk rejection as a last-resort sanction for persistently low-quality reviews.
- **ACL Rolling Review (2025)** introduced issue codes (I1–I12) that allow authors to formally report problematic reviews, including rude tone, unsupported novelty criticism, and LLM-generated content.

These policies exist because irresponsible reviews cause real harm: they waste authors' time, damage careers, and erode trust in the scientific process. Understanding these policies is part of understanding what it means to be a reviewer today.

---
*This guideline originated in paper-presentation seminar teaching. It is provided as a reference for structuring reviews and grounding evaluative judgments.*

## Further Readings

**Reviewer guidelines from major conferences (dated examples):**
- ICML 2026 Reviewer Instructions — Includes the Claims & Evidence review form and 
  LLM use policies. https://icml.cc/Conferences/2026/ReviewerInstructions
- ICLR 2026 Reviewer Guide — Includes two sample good reviews 
  (leaning-accept and leaning-reject) and LLM disclosure policy. 
  https://iclr.cc/Conferences/2026/ReviewerGuide
- CVPR 2026 Reviewer Guidelines — Introduces the Responsible Reviewing 
  Policy, including sanctions for LLM-generated and low-quality reviews. 
  https://cvpr.thecvf.com/Conferences/2026/ReviewerGuidelines
- ICML 2022 Reviewer Tutorial (video) — A video walkthrough of the 
  review process; the principles remain current even as policies evolve. 
  https://icml.cc/Conferences/2022/ReviewerTutorial

**Blog posts and practitioner guides:**
- Austin Tripp, "My review guide for ML conference papers" (2025) — 
  A practical decision framework ("accept = correct AND (result OR idea)") 
  with real examples. An alternative perspective to the P1/P2 framework 
  in this guideline. https://www.austintripp.ca/blog/2025-06-22-ml-conference-review-guide/
- Niklas Elmqvist, "Mistakes Reviewers Make" (2016) — A thorough 
  catalogue of common reviewer errors. Despite its age, the mistakes 
  described remain prevalent today. https://niklaselmqvist.medium.com/mistakes-reviewers-make-ce3a4c595aa2
- NeurIPS 2025 Responsible Reviewing Initiative — Enforcement 
  mechanisms for review quality and timeliness. 
  https://blog.neurips.cc/2025/05/02/responsible-reviewing-initiative-for-neurips-2025/

**Seeing real reviews:**
- OpenReview.net — Browse actual peer reviews for ICLR, NeurIPS, and 
  other venues. Reading 2–3 reviews of a paper you already know is 
  the fastest way to calibrate your own reviewing standard. 
  https://openreview.net

**On the peer review system:**
- Yoshua Bengio, "Time to rethink the publication process in machine 
  learning" (2020) — A broader reflection on incentive structures and 
  systemic issues in ML peer review. 
  https://yoshuabengio.org/2020/02/26/time-to-rethink-the-publication-process-in-machine-learning/
