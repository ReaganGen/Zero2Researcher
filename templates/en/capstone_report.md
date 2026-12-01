# Capstone research report (simplified 4-page conference-paper format)

> **Length**: the main text (Abstract through Limitations) is at most **4 pages** (A4 or Letter; single-column 11pt or a two-column conference template are both fine). References, the AI assistant use statement, Reproducibility, and appendices **don't count** toward the page limit. Delete every line that starts with `>` before you export to PDF.
> **Layout**: you can use the NeurIPS / ICLR LaTeX template directly (e.g. the [ICLR Master-Template](https://github.com/ICLR/Master-Template)), Overleaf, or an equivalent layout in Word / Google Docs; just organize it under the section headings below.
> **Self-assessment**: use the four dimensions of the research experiment self-assessment rubric in Learning Guide §2.5: **experimental design 30% · execution 30% · analysis and interpretation 30% · presentation 10%**. The parentheses after each section heading name the dimension that section mainly corresponds to.
> **A rigorously designed "negative result" makes just as good a report.** What counts is whether the evidence supports the conclusions, not whether the numbers are the highest.

- Title:
- Author:
- Date:
- Reproducible notebook: (Colab link or repo path)
- Lab notebook: (link)

---

## Abstract (≤ 150 words, presentation)

> In 4–5 sentences, answer in order: what question you studied → which default assumption you flipped (bit flip) → how you did it (data, models, controls) → the main finding (with one number: mean ± standard deviation, n = number of seeds) → what it means. Don't write sentences with no information in them, like "we ran many experiments."

(Write here)

---

## 1 · Introduction (about 0.5 page, experimental design)

> First paragraph: what the problem is and why it's worth asking. Second paragraph: what the field assumes by default, and what you flipped it into (your week 8 bit flip worksheet). Third paragraph: your **falsifiable hypothesis**: what result would support it, and what result would refute it. Finally, list your contributions in 2–3 bullets; each one must have matching evidence in section 4.

**Default assumption → flipped**:

**Hypothesis (and what result would refute it)**:

**Contributions**:

1. 
2. 

---

## 2 · Related Work (about 0.3 page, analysis and interpretation)

> At least 5 related works, grouped by theme (e.g. "the effect of pretraining on small data", "ablation studies of data augmentation"). For each group, say clearly what others did, what they concluded, and how your work differs from theirs. Cite as "Author (year)" and put the full entries in the references. Don't just list one abstract after another.

(Write here)

---

## 3 · Method / Experimental Setup (about 1 page, experimental design)

> The standard for this section: a peer who reads only this section could redo your experiment.

**3.1 Data and splits**: dataset name and version, sample size, how train / validation / test are split, how leakage is avoided (could samples from the same source end up in both the training and test sets?).

**3.2 Models and baselines**: the main model; the **baselines** (at least one simple but strong baseline, e.g. TF-IDF + logistic regression, a random forest, a linear probe); whether the baselines were tuned as carefully as the main model.

**3.3 Variables** (the three-way split from the Tuning Playbook in week 9)

| Category | Values in this experiment | Notes (for nuisance hyperparameters, say "how they were tuned") |
| --- | --- | --- |
| Scientific hyperparameters (whose effect you want to measure) | | |
| Nuisance hyperparameters (tuned separately for each scientific value) | | |
| Fixed hyperparameters (conclusions hold only at these values) | | |

**3.4 Metrics and statistics**: the main metric and how it's computed; **number of random seeds (≥ 3)**; how results are reported (mean ± standard deviation; if you use bootstrap confidence intervals, state the number of resamples); your criterion for "a difference" (is the difference larger than the between-seed standard deviation?).

**3.5 Compute budget**: hardware (e.g. Colab T4), time per run, total number of runs.

---

## 4 · Experiments (about 1.5 pages, execution + analysis and interpretation)

> Every figure: axis labels, units, error bars (or shaded bands across seeds), a legend; **a title that states the conclusion** ("Pre-training helps only below 500 labels", not "Accuracy vs. training size"). Every table: mean ± standard deviation and n. Every number quoted in the text must be findable in the notebook's output.

**4.1 Main results: comparison with the baselines**

| Method | Metric 1 (mean ± std, n = number of seeds) | Metric 2 | Notes |
| --- | --- | --- | --- |
| Baseline | | | |
| Main method | | | |

(Main results figure, Figure 1)

**4.2 Ablations**: remove (or replace) **one** component at a time, with every other setting exactly the same as the main method (the same set of seeds, the same split, the same training budget).

| Setting | Metric (mean ± std, n) | Change relative to the main method | Difference > 1 std? |
| --- | --- | --- | --- |
| Main method (full) | | — | — |
| − Component A | | | |
| − Component B | | | |

(Ablation figure, Figure 2)

**4.3 Multi-seed statistics and robustness**: how much do results vary between seeds? How far apart are the best and worst seeds? Does the conclusion point the same way on every seed? (If applicable) does the conclusion hold at different data sizes / different hyperparameters?

**4.4 Failure cases and analysis**: pick 2–3 concrete failures (misclassified images, failed generations, seeds that never learn, ...) and explain what limitation of the method they reveal.

**4.5 Conclusion** (two or three sentences; **the conclusion must not go beyond the evidence**): was your hypothesis supported, refuted, or is the evidence insufficient? Within what scope does it hold?

---

## 5 · Limitations (about 0.3 page, analysis and interpretation)

> Write at least three points: (1) the scope in which the conclusions hold (datasets, scale, the values of the fixed hyperparameters); (2) which **competing explanations you haven't ruled out** (and what experiment it would take to rule them out); (3) next steps: one testable follow-up hypothesis, and the minimal experiment to test it.

1. 
2. 
3. 

---

## 6 · References (not counted toward the page limit)

> At least 5, in one consistent format (authors, year, title, venue / journal, arXiv number or DOI). Cite datasets and major codebases too.

1. 

---

## 7 · AI assistant use statement (not counted toward the page limit)

> The course recommends using AI coding assistants to write code only from week 9 on; if you used one, say so honestly. Fill in each item:

- Which tools you used (e.g. Claude, ChatGPT, Copilot):
- Which parts you used them for (which functions in the code, which paragraphs of the report, literature search, ...):
- How you checked their output (against documentation, by writing tests, by working small examples by hand, against the original paper, ...):
- Was there anything the AI got wrong that you caught and fixed:
- I confirm: I take responsibility for the experiments, numbers, and conclusions in this report, and I can explain any piece of code in the notebook. Signature:

---

## 8 · Reproducibility (not counted toward the page limit)

- [ ] Notebook link: ; "Restart and run all" in a fresh runtime completes in one go (date: ____, time taken: ____ minutes, hardware: ____)
- [ ] Dependencies and versions (the packages and version numbers you `pip install`, or a requirements file):
- [ ] Data is downloaded / loaded automatically, with no manual steps (if you use your own lab's data: explain how to get it and the preprocessing script):
- [ ] Random seeds: ____ (every source of randomness is fixed: data splits, initialization, data shuffling)
- [ ] Every number and every figure in the report can be found in the notebook output (note the corresponding cell)
- [ ] The lab notebook is complete (each entry has a date, hypothesis, independent variable, controlled variables, seeds, results, interpretation, and next steps)

---

## Final check before you finalize

- [ ] Main text ≤ 4 pages; all prompt lines deleted
- [ ] The hypothesis is falsifiable, and states what result would refute it
- [ ] Only one scientific variable is changed; nuisance hyperparameters are tuned separately for each value; there's an appropriate baseline
- [ ] Splits have no leakage; ≥ 3 seeds; every result is mean ± standard deviation, and figures have error bars
- [ ] Each ablation changes only one component, with every other setting exactly the same
- [ ] Conclusions don't go beyond the evidence; Limitations has at least three points
- [ ] The AI assistant use statement and Reproducibility are filled in
