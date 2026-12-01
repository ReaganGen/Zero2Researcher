# Capstone peer-review form

> **How to use it**: three ways. **Self-review**: once your report is written, let it sit for a day, pretend it's a paper someone else submitted, and fill in a complete form. **Swapped review**: exchange reports with a study partner (first draft or final; watch the recorded talk too if there is one), each fill in a form, and give it to the other person within 24 hours. **AI review**: give the report and this form to an AI assistant and ask it to play the reviewer; you have to decide for yourself whether to accept each of its comments. If you're only watching someone's recorded talk, just fill in the "Quick talk review" section at the end.
> **Where the fields come from**: everything follows the **NeurIPS 2025** reviewer form: Summary, Strengths and Weaknesses (split into sections 2 and 3 here so you can list items one by one), Questions, Limitations, the four scores Quality / Clarity / Significance / Originality (1–4 each), an Overall score (1–6), and Confidence (1–5). The NeurIPS 2024 and earlier forms used the three scores Soundness / Presentation / Contribution and a 1–10 overall score; this form doesn't mix them in. Overall borrows the 2025 1–6 scale, but the description of each level has been rewritten for this course (the NeurIPS original is an acceptance recommendation, from Strong Reject to Strong Accept). There are also two items specific to this course: **novelty / does the bit flip hold up**, and an **experimental design checklist**.
> **Principles**: criticize the work, not the person; for every criticism, give a specific location (which section, which figure) and an actionable suggestion for improvement; summarize first, then evaluate. If you can't write the Summary, something is wrong with the report (or with your reading).

- Reviewer (for a self-review, write your own name):
- Project under review (author / title):
- Based on: □ first draft of the report □ final report □ recorded talk □ notebook

---

## 1 · Summary (retell it in your own words)

> 3–5 sentences: the research question, the method, the main results (with numbers), and the authors' conclusion. Don't evaluate; just retell. When the author reads this paragraph, they should be able to say, "Yes, that's what I did."

(Write here)

## 2 · Strengths (at least 2)

> Point out specifically what was done well, e.g. "the ablation table removes only one component at a time, and every row uses the same 3 seeds."

1. 
2. 

## 3 · Weaknesses (at least 2, ordered by severity)

> For each one, say what the problem is, where it is (which section / which figure), why it matters (could it undermine the conclusions?), and how to improve it. Distinguish "problems that undermine the conclusions" from "minor presentation issues."

1. 
2. 

## 4 · Questions (for the author, 3–5)

> Ask the questions **whose answers could change your scores**, e.g. "How was the baseline's learning rate chosen?" "If you doubled the training budget, would the gap still be there?" In a self-review, these are the questions your report should answer in advance.

1. 
2. 
3. 

## 5 · Scores (1–4: 1 = poor, 2 = fair, 3 = good, 4 = excellent)

| Dimension | Score | One-sentence reason |
| --- | --- | --- |
| **Quality** (technical quality: can the experiments test the claims, is uncertainty quantified, are the conclusions supported by evidence) | | |
| **Clarity** (clear structure; figures and tables are readable without the talk) | | |
| **Significance** (what new thing do we know about this problem because of this work) | | |
| **Originality** (what's new about the question or the method; fill this in alongside the bit flip in section 6) | | |

## 6 · Novelty: does the bit flip hold up (specific to this course)

- The default assumption the author claims to flip:
- Is this "default assumption" really widespread in the field? □ Yes □ Partly □ No (explain):
- Do the experimental results actually test this flip (rather than testing something else)? □ Yes □ Partly □ No (explain):
- If the result is negative, did the author report it honestly and discuss what it means? □ Yes □ No □ N/A

> A reminder: the grading notes for MIT 6.7960's final project also point out that applying an off-the-shelf method to a new dataset is not, in itself, novel. This course understands novelty through the bit flip: asking a question the field by default doesn't ask (this sentence is the course's interpretation, not MIT's wording).

## 7 · Experimental design checklist (specific to this course)

| Item | Yes / No / Unclear | Evidence or location |
| --- | --- | --- |
| A clear, falsifiable hypothesis (states what result would refute it) | | |
| Only one scientific variable changed, all other conditions the same | | |
| Nuisance hyperparameters (e.g. the learning rate) tuned separately for each scientific value | | |
| An appropriate baseline, and the baseline was tuned carefully too | | |
| Train / validation / test splits have no leakage; no model selection on the test set | | |
| At least 3 random seeds | | |
| Results reported as mean ± standard deviation (n), with error bars on the figures | | |
| Each ablation removes only one component, with settings exactly the same as the main method | | |
| Conclusions don't go beyond the evidence (e.g. a result on a single dataset isn't presented as a general law) | | |
| At least one limitation and one follow-up hypothesis are discussed | | |
| The notebook reproduces in one click, and the numbers in the report can be found in its output | | |
| There is an AI assistant use statement | | |

## 8 · Limitations (did the author discuss the limitations adequately)

- □ Adequately □ Partly □ Not enough. The most important limitation the author didn't mention, in your view:

## 9 · Overall assessment

- **Overall** (1–6; scale borrowed from NeurIPS 2025, descriptions rewritten for this course): 1 = fundamental problems · 2 = many problems · 3 = borderline acceptable · 4 = acceptable · 5 = good · 6 = very good: ____
- **Confidence** (1–5, as in NeurIPS 2025): 1 = mostly a guess · 3 = fairly confident, but may have missed details · 5 = very confident: ____
- If the author could do only **one more thing** to strengthen this work, what would you suggest?

---

## Quick talk review (fill in while watching a recorded talk, about 2 minutes)

| Speaker | Are the question and hypothesis clear (1–4) | Are the figures readable without the talk (1–4) | ≥ 3 seeds and error bars? (yes / no) | Within 15 minutes? (yes / no) | One suggestion |
| --- | --- | --- | --- | --- | --- |
| | | | | | |
| | | | | | |
