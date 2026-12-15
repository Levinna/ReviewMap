# Annotation Guideline: Classifying the Evaluative Function of Peer Review Comments

**Version 1.14 — April 2026**
---

## 1. Purpose

This guideline provides instructions for classifying peer review comments from ML/CS venues by the **evaluative function** each comment performs: **Assessment (ASM)** or **Calibration (CAL)**.

- **ASM** evaluates **what the paper does or how it does it** — whether claims are supported and standards are met.
- **CAL** evaluates **why the work matters** — the contribution's novelty, significance, importance, or venue fit.

---

## 2. Output Format

Each comment receives the following fields:

| Field | Values | When |
|-------|--------|------|
| `code` | ASM / CAL | Always |
| `claim_relevant` | yes / no | ASM only |
| `standard_relevant` | yes / no | ASM only |
| `grounded` | yes / no | CAL only |
| `note` | Free text | When deliberating between codes, or when recording grounding evidence |

**Coding unit:** Each individual comment as delimited by the reviewer under Strengths (S1, S2, …), Weaknesses (W1, W2, …), or Questions (Q1, Q2, …). Code only official reviews.

---

## 3. Identifying Claims (Required Before Coding)

Before coding any comments, read the paper's **abstract, introduction, and conclusion** and list the main claims. A claim is any assertion the paper explicitly makes — empirical results, scope, design properties, or performance characteristics.

Examples of claims:
- "achieves state-of-the-art performance on X"
- "our method is model-agnostic and can be applied to any architecture"

This claim list is your reference for determining `claim_relevant` in §6.

---

## 4. Category Definitions

### 4.1 Assessment (ASM)

A comment is ASM when it evaluates **what the paper does or how it does it** — whether claims are supported, methods are sound, standards are met, or presentation is adequate. ASM examines the paper's content against its own assertions or against accepted scholarly practices.

To recognize ASM, ask two questions:
- Does this comment evaluate whether a **specific claim** is supported by evidence? (paper vs its own assertions)
- Does this comment evaluate whether the paper meets a **field-wide standard**? (paper vs accepted practices)

If either answer is yes, the comment is ASM.

**ASM encompasses both positive and negative assessments:**

- "The analysis clearly demonstrates the contribution of each proposed component." — evaluates what the paper did (claim support).
- "The paper claims real-time performance but the reported latency excludes preprocessing time." — evaluates what the paper claimed vs showed.
- "The paper is well-written and easy to follow." — evaluates how the paper presents its work.
- "The experimental setup is not described in sufficient detail for reproduction." — evaluates what is missing (standard).

### 4.2 Calibration (CAL)

A comment is CAL when it evaluates **why the work matters** — positioning the contribution in the field by judging its novelty, significance, importance, or venue fit.

**CAL encompasses both positive and negative calibrations:**

- "This is the first computational work to link X and Y." — positions the work as novel; the point is why it matters, not what was done.
- "The novelty is limited — similar approaches have been widely explored." — judges why the work does not matter (novelty).
- "This will change how the field thinks about X." — judges why the work matters (significance).
- "The contribution is incremental." — judges why the work does not matter (significance).

---

## 5. Distinguishing ASM vs CAL

When a comment touches both assessment and calibration, code the **dominant evaluative function**. To determine dominance, ask: is the comment ultimately about **what the paper does**, or about **why the work matters**?

Use the `note` field to record any secondary dimension you considered. Interrogative form does not determine the label — questions should be coded by the evaluative function they perform.

| Comment | Code | Reasoning |
|---------|------|-----------|
| "This is an invaluable contribution with careful detail and rigor" | **CAL** | Mixed: ultimately about why the work matters (invaluable), not about the detail itself |
| "The results are impressive but the comparison with prior work is unfair" | **ASM** | Mixed: ultimately about what the paper does (unfair comparison), not about impressiveness |

---

## 6. ASM Attributes

For each comment coded ASM, record two attributes:

**`claim_relevant`**: Does the comment evaluate the support for a **specific claim** listed in §3? (yes / no). This checks the paper against **its own assertions** — did the paper do what it said?

**`standard_relevant`**: Does the comment evaluate whether the paper meets a **field-wide standard** that applies regardless of what the paper claims? (yes / no). This checks the paper against **accepted scholarly practices** — did the paper do what is expected?

Both can be yes simultaneously. At least one must be yes; if neither applies, reconsider whether the comment is CAL.

---

## 7. CAL Attribute

For each comment coded CAL, record:

**`grounded`**: Does the review text contain **traceable evidence** supporting the value judgment? (yes / no). If yes, briefly note the evidence in the `note` field.

Traceable evidence includes the reviewer's own assessment of the paper, a specific reference to the paper's content, or a comparison with other work. Identifying the feature being evaluated does not by itself count as evidence.

- Grounded: "The improvement is marginal — only X% over the compared method." (evidence: inline, X% figure)
- Ungrounded: "This is a strong contribution to the field."

---

## 8. Uncertain Cases (FLAG)

If you cannot determine whether a comment is ASM or CAL, output FLAG as the code.
