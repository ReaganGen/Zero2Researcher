## Replication plan · Date: ____

> Read the paper and fill in `paper_reading_worksheet.md` before you write this plan. The rule: **write down your expectations first, then run anything.**
> "Acceptance criteria" decided after the runs aren't acceptance criteria. Timeline: choose the paper in week 13 → progress self-check in week 14 → replication report in week 15.

- Paper (authors, title, venue/journal, year):
- Replication target (one figure or one table, by number; pick only one):
- Which claim in the paper it supports:

### The paper's settings (copy each one out and note which section of the paper it comes from; write "not given" if the paper doesn't say)

- Model / architecture:
- Dataset and preprocessing:
- Train / validation / test split:
- Optimizer, learning rate, and its schedule:
- Batch size, number of training epochs or steps:
- Regularization (dropout, weight decay, data augmentation, ...):
- Number of runs / random seeds:
- Evaluation metric (training error or test error? accuracy or loss?):

### My settings

- Every difference from the paper (e.g. shorter training, a smaller network, a different framework), and the reason for it:
- Data (source, how it's downloaded, splits):
- Random seeds and statistics (how many seeds; report mean ± standard deviation):
- Baseline / control group:

### Expectations and acceptance

- The values or curve shape reported in the paper:
- The range of values I expect under my shortened settings:
- **Am I replicating the trend or the numbers** (pick one):
- Acceptance criteria (what result counts as "replicated", and what counts as "not replicated"; write both):

### Budget and risks

- Time budget (Colab T4): about ___ minutes per run × ___ runs = ___ minutes; plus ___ for debugging
- Biggest risk (the one thing most likely to make the replication fail):
- How I'll handle it:
- If I don't manage to replicate it in the end, how will I tell whether "my implementation is wrong" or "the paper's conclusion doesn't hold under my settings":
