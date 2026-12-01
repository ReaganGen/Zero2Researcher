## Paper-reading worksheet · Date: ____

> Based on the three-pass method from S. Keshav, "How to Read a Paper", *ACM SIGCOMM Computer Communication Review* 37(3), 2007.
> Finish each pass before you fill in the next part. After the first pass you may decide "not to read any further", and that's a legitimate conclusion too.

- Paper (authors, title, venue/journal, year, arXiv number or link):
- Why I'm reading it (what problem of mine it should solve):

### First pass (5–10 minutes): a bird's-eye view

Read only the title, abstract, and introduction, the section and subsection headings, and the conclusion; glance at the references to see which ones you recognize. Then answer Keshav's **5 Cs**:

- Category: what kind of paper is this? (new method / analysis of existing methods / new dataset or benchmark / system / survey)
- Context: which existing work does it build on? What theory or existing methods does it rely on?
- Correctness: do its assumptions look valid?
- Contributions: the main contributions the authors claim (at most 3, in your own words):
- Clarity: is it well written? Which parts can't you follow?
- First-pass verdict: is it worth a second pass? Why?

### Second pass (about 1 hour): grasp the content, skip the proofs

- Go through the key figures and tables one by one: what are the axes, what are the units, are there error bars (how many seeds/runs)? Do the figures and tables really support what the text says?
- **Terms in the text you didn't understand** (list them and look them up later):
- References worth following up (at most 3, and say why):
- Retell the paper in three to five sentences (without looking at it, as if to someone who hasn't read it):

### Third pass (from a replicator's point of view, several hours): redo the work in your head

- If I were doing this, how would I design the experiments? How does that differ from what the authors did?
- Implicit assumptions and unstated details (the places a replication is most likely to get stuck):
- Weaknesses or alternative explanations I can think of:
- Possible follow-up work:

### Locator table (complete after the second pass)

For each row, write **where** (section / page / figure or table number) and **one sentence** (in your own words, not copied from the paper).

| Element | Location | One sentence |
| --- | --- | --- |
| Problem (what it solves, why it's hard) |  |  |
| Claim (what the authors say they achieved) |  |  |
| Method (the core idea, the part you can state in one sentence) |  |  |
| Baselines (compared against what; were the baselines tuned fairly) |  |  |
| Ablations (which component was removed, and what happened) |  |  |
| Data and splits (datasets, how train/validation/test were split, any leakage risk) |  |  |
| Key figure/table (the one that supports the claim) |  |  |
| Evaluation metrics and training configuration (needed for replication) |  |  |

### The figure/table I plan to replicate

- Number and content:
- Which claim in the table above it supports:
- The values or curve shape reported in the paper:
