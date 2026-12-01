# Paper replication report

> **Length**: at most 2 pages of main text (about 600–900 words + 1 comparison figure + 1 comparison table). Delete every line that starts with `>` before you finalize.
> **Self-assessment** (the replication report self-assessment rubric in Learning Guide §2.5): clear replication scope 20% · comparison of results 40% · analysis of differences 30% · reproducibility 10%.
> The parentheses after each section heading name the rubric dimension that section corresponds to.

- Name:
- Date:
- Paper (authors, year, title, venue/journal, arXiv number or DOI):
- Replication target (one sentence: which figure / which rows of which table in the paper you replicated):
- Notebook link (Colab or repo path):

---

## 1 · Replication scope (clear replication scope · 20%)

> State clearly what you replicated and what you didn't. After reading this section, a reviewer should be able to point to the exact figure or rows of numbers in the paper that you replicated.

**1.1 What was replicated**: Figure __ / Table __ of the paper (page __). The claim in the paper it supports is:

**1.2 The paper's settings vs. mine** (item by item; write it out even when they're "the same")

| Item | Paper's setting (cite the source: § / page / appendix) | My setting | Same / different |
| --- | --- | --- | --- |
| Dataset and version | | | |
| Train / validation / test split | | | |
| Preprocessing (normalization, augmentation, etc.) | | | |
| Model architecture | | | |
| Optimizer and learning rate (including schedule) | | | |
| Batch size / training steps or epochs | | | |
| Regularization (dropout, weight decay, etc.) | | | |
| Evaluation metric and how it's computed | | | |
| Number of random seeds | | | |

**1.3 Deliberate simplifications** (settings you changed because of compute or time, and the direction in which you expect each to affect the results):

- 

**1.4 What counts as replicated**: this report checks □ the numbers  □ the trend (e.g. "A converges faster than B", "deep plain networks have higher training error"). Reason:

---

## 2 · Comparison of results (comparison of results · 40%)

> Put the paper's numbers and yours **side by side**, and **quantify the differences** (absolute difference, relative difference, and whether the difference exceeds your between-seed standard deviation).
> Your results need at least 3 seeds, written as "mean ± standard deviation". If the paper gives only curves and no numbers, read the values off the figure and mark them "read from the figure, approx."

**2.1 Comparison table**

| Setting / method | Paper's value | My result (mean ± std, n = number of seeds) | Absolute difference (mine − paper) | Relative difference | Difference > 1 std? |
| --- | --- | --- | --- | --- | --- |
| | | | | | |
| | | | | | |

**2.2 Comparison figure**: place the paper's figure (a screenshot, with its source) next to yours. Your figure needs axis labels, units, and error bars (or shaded bands across seeds), and its title should state the conclusion.

(figure)

**2.3 Conclusion** (two or three sentences; the conclusion must not go beyond the evidence): which parts were replicated successfully, partially, or not at all? Does the paper's claim hold under your settings?

- 

---

## 3 · Analysis of differences (analysis of differences · 30%)

> For each clear difference, propose a **testable** hypothesis: spell out "if this hypothesis is right, what to change and what you should see."
> Common sources: data version, split, preprocessing, hyperparameters and learning-rate schedule, number of training steps, randomness, how the metric is computed.
> "It might be randomness" is not testable. Write "with N seeds, the difference should fall within ±x" instead.

| # | Observed difference | Hypothesized cause | How to test it (change only one variable) | Expected result if the hypothesis holds | Tested yet? / Result |
| --- | --- | --- | --- | --- | --- |
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

**3.1 Explanations already ruled out** (checks you ran that didn't explain the difference are valuable too):

- 

**3.2 The experiment I'd run first if I had one more week**:

- 

---

## 4 · Reproducibility (reproducibility · 10%)

> The standard: someone opens your notebook, clicks "Run all" once, and gets every number and figure in this report.

- [ ] The notebook runs from top to bottom in one click without errors (date of the last full run: ____; time taken: ____; hardware: CPU / Colab T4 / other)
- [ ] The first cell installs dependencies and prints the versions of key libraries (torch, torchvision, etc.):
- [ ] All random seeds are fixed at the top of the code and listed in this report:
- [ ] Data is downloaded or loaded by code, with no manual steps (data source and version):
- [ ] Every number in the report can be found in the notebook output (table cells ↔ output cells, one to one)
- [ ] Result files (CSV / figures) are written by code, at the path:

---

## 5 · References

1. The paper replicated:
2. Code implementations consulted (repo link and license):
3. Other:

---

> **Final check before you finalize** (tick each item against the rubric)
>
> - [ ] Section 1 lets a reader locate the replication target in the paper precisely; every one of the paper's settings cites its source
> - [ ] In section 2, every number from the paper has my number, the difference, and the number of seeds next to it
> - [ ] In section 3, every hypothesis says "what to change and what I expect to see"
> - [ ] Every item in section 4 is ticked, or explains why it couldn't be done
> - [ ] The main text is at most 2 pages
