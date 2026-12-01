# Zero2Researcher · Learning Guide

[中文版](学习指南.md)

Oct 31, 2026 · @Reagan

## 1. Welcome

**This self-study course takes lab biologists with no programming background, over 20 weeks, to the point of being "beginning AI researchers" who can run a rigorous computational experiment on their own.** The lectures and exercises take about 172 hours, plus weekly homework. You don't need to know how to program, and you don't need formal training in linear algebra or probability. The experience you already have in experimental design, thinking in controls, and analyzing data will be your most important asset in this course.

The lectures and homework use the most classic datasets in AI teaching: Iris, the Titanic passengers, handwritten digits (MNIST), clothing images (FashionMNIST), small CIFAR-10 images, IMDB movie reviews, Shakespeare's text, and so on. They are clean and simple, and there's plenty written about them online, so you can put all your energy into the *methods*. Once you've learned the methods, you can apply them to your own lab's data in the Capstone project.

### After this course you will be able to

1. Use Python to turn a raw dataset into a form you can train a model on.
2. Write a PyTorch training loop from scratch, and explain step by step how the model learns.
3. Build a "simple to complex" baseline ladder for a problem.
4. Change one component of an existing model, and use a controlled experiment to decide whether the change really helps.
5. Recognize and avoid traps like data leakage that make results "look great."
6. Explain what problems MLPs, CNNs, Transformers, GNNs, VAEs, Flow Matching, DDPM, reinforcement learning, and AI agents each solve.
7. Read and understand the methods section of a classic AI paper, and replicate one of its results.

### How your lab experience carries over

| What you do in the lab | What it corresponds to in this course |
| --- | --- |
| Propose a scientific hypothesis | Propose a hypothesis about a model or method |
| Set up treatment and control groups | Set up the model under test and baseline models |
| Change one experimental condition | Change one model component or hyperparameter |
| Hold other variables constant | Separate the variable you're studying from nuisance variables that need their own tuning |
| Run biological replicates | Use multiple random seeds and cross-validation |
| Verify a mechanism | Run ablations |
| Watch for contamination and false positives | Hunt for data leakage |
| Read the literature and repeat others' experiments | Read and replicate papers |
| Lab-meeting presentations and peer review | Capstone report and peer review |

### How to take this course

- **Three notebooks each week**: the lecture (`XX_lecture`) has four sections, S1–S4, of about 2 hours each. It explains the principles first, then leaves the key code for you to write as you follow along. The exercises (`XX_exercises`) and homework (`XX_homework`) apply the same methods to new problems. Every cell that says `# Write your code here` is yours to complete. Homework takes about 4–6 hours a week in weeks 1–9 and about 5–8 hours in weeks 10–20, more during the Capstone stage.
- **Self-checks instead of grading**: cells that run `ck.xxx(...)` check your results automatically: ✅ means passed, and ❌ comes with a hint. The lectures, exercises, and homework come with no answer keys. The check function tells you whether you're right, and the hint tells you what to look at next.
- **Every new model is learned in three steps**: first run a ready-made implementation and see the result → then implement its core yourself from scratch → finally modify it and experiment.
- **Minimal examples first, then classic datasets**: the lectures explain the principles with a few points or a short piece of text; the homework switches to larger classic datasets.
- **Everything runs in Google Colab**: all you need is a Google account and a browser, no GPU of your own. The full experiments in week 14 use Colab's free T4 GPU.
- **When you're stuck**: after 15 minutes, try a different approach. Read the last line of the error, shrink the problem to the smallest case, go back to the lecture, check the official docs. If that still doesn't work, ask in the course repo's Issues, and include the error message and what you've already tried. The most common reason people fail this course isn't lack of ability. It's staying stuck alone for too long.
- **Study partner (optional)**: weeks 12, 15, 19, and 20 include a design self-review, a replication report, and peer review, which work better with someone to swap reviews with. It's fine if you don't have one: each step explains how to review it yourself and how to ask an AI assistant to play the reviewer.

## 2. Ground rules

### 2.1 Using AI coding assistants

- **Weeks 1–8**: for the from-scratch homework (Python exercises, gradient descent for linear regression, micrograd, the training loop), **don't** use an AI coding assistant to write code. You can ask AI to explain an error message, but don't let it write the code for you. The understanding you build in these weeks is the foundation for reading and modifying any model later.
- **Weeks 9–20**: you may use one, but every homework needs a short "code walkthrough" in which you explain in your own words what the key code does, and note which parts were AI-generated.
- **The Capstone report** should state which steps you used an AI assistant for and how you checked its output.

### 2.2 Lab notebook

Record every computational experiment the way you would in a wet lab. From week 6 on, every research-style homework needs lab-notebook entries. Each entry includes: date, hypothesis, independent variable, controlled variables, random seeds, results (numbers and figures), interpretation, and next steps. See Part 7 for the template.

### 2.3 Minimal experimental unit

From week 6 on, every research-style homework includes at least:

1. **One baseline**: a simpler model or the unmodified version.
2. **One controlled change**: change only the one factor you're studying.
3. **At least 3 random seeds**: the equivalent of biological replicates.
4. **Report mean ± standard deviation**, with error bars on the plots.

### 2.4 Self-explanation

After you write the "code walkthrough" for each homework, spend about 5 more minutes on self-explanation: pick a random stretch of about 10 lines of code from the homework, and without looking at the comments, answer three questions. What are these lines doing? What is the shape of each tensor? Before making a small change (swap the activation function, change a dimension, add a print), predict the result, then run it to check. Whatever you can't explain is what you need to go back and understand. The week 7 and week 17 homework each include a more complete walkthrough. If you have a study partner, pick a random stretch for each other to explain.

### 2.5 Self-assessment rubrics

This course has no exams and no grades. Use the rubrics below to score yourself after each research experiment, the replication report, and the Capstone. For each item, cite your evidence (which section of the report, which figure). The item with the biggest gap is the one to improve first next time.

**Research experiment self-assessment rubric** (the research experiments in weeks 9, 10, 14, 17, and 18, and the Capstone final report)

| Dimension | Weight | What excellent looks like |
| --- | --- | --- |
| Experimental design | 30% | A clear hypothesis; only one scientific variable changed; nuisance variables tuned separately; an appropriate baseline; splits without leakage |
| Execution | 30% | At least 3 seeds; reproducible code; complete records |
| Analysis and interpretation | 30% | Reports mean ± standard deviation; conclusions don't go beyond the evidence; names at least one limitation and one follow-up hypothesis |
| Presentation | 10% | Figures have axis labels, units, and error bars; the writing is concise |

**Replication report self-assessment rubric** (week 15)

| Dimension | Weight | What excellent looks like |
| --- | --- | --- |
| Clear replication scope | 20% | States exactly which figure or table was replicated and which of the paper's settings were used |
| Comparison of results | 40% | Places your numbers next to the paper's; quantifies the differences |
| Analysis of differences | 30% | Proposes testable hypotheses for the causes of the differences (data version, splits, hyperparameters, randomness) |
| Reproducibility | 10% | The notebook runs end to end in one click |

**Is the lab notebook complete?** Every entry needs a date, hypothesis, independent variable, controlled variables, random seeds, results (numbers and figures), interpretation, and next steps. An entry missing the "hypothesis" or the "controlled variables" counts as incomplete.

## 3. The 20-week schedule

The course has 7 stages: Python (weeks 1–3) → classical machine learning (weeks 4–6) → deep learning foundations (weeks 7–9) → CNNs and Transformers (weeks 10–12) → pretrained models, paper replication, and VAEs (weeks 13–15) → Flow Matching and DDPM (weeks 16–17) → reinforcement learning, AI agents, and the Capstone (weeks 18–20).

| Week | Topic | By the end of the week you can | Main output |
| --- | --- | --- | --- |
| 1 | Python I: variables, containers, loops | Analyze a class grade sheet with code and find data-entry errors | Homework 1 |
| 2 | Python II: functions, files, NumPy, plotting | Count word frequencies in Shakespeare's lines; treat handwritten-digit images as arrays | Homework 2 |
| 3 | Python III: Pandas, debugging, classes | Analyze the Titanic passenger data; run your first classifier | Homework 3; Python checkpoint |
| 4 | Linear regression and gradient descent | Implement gradient descent from scratch and explain the effect of the learning rate | Homework 4 |
| 5 | Classification, evaluation, cross-validation, tree models | Compare two classifiers with proper cross-validation | Homework 5 |
| 6 | Unsupervised learning and the baseline ladder | Reduce and cluster handwritten digits; build baselines for movie-review sentiment classification | Homework 6; first lab-notebook entry |
| 7 | Neural networks and micrograd | Implement backpropagation from scratch | Homework 7 |
| 8 | PyTorch and the training loop | Write a complete training loop from scratch | Homework 8; **Capstone topic choice** |
| 9 | Optimization, regularization, and debugging | Diagnose training failures; design a controlled hyperparameter experiment | **Research experiment 1** |
| 10 | CNNs and inductive bias | Classify CIFAR-10 images with a CNN; classify movie reviews with a 1D CNN | **Research experiment 2**; **Capstone proposal** |
| 11 | Attention and Transformers | Implement attention and a Transformer encoder from scratch | Homework 11 |
| 12 | Training a small language model | Train a character-level GPT that writes "Shakespeare" | Homework 12; **Capstone design self-review** |
| 13 | GNNs and pretraining concepts | Classify a citation network with a GNN; make predictions from DistilBERT embeddings | Homework 13; **paper replication kickoff** |
| 14 | Fine-tuning pretrained models and LoRA | Fine-tune DistilBERT and compare three adaptation methods | **Research experiment 3** |
| 15 | Autoencoders and VAEs | Implement a VAE and generate new handwritten digits | Homework 15; **replication report** |
| 16 | Flow Matching | Implement Flow Matching and scale it from 2D distributions to MNIST | Homework 16; **Capstone baseline** |
| 17 | DDPM and conditional generation | Implement DDPM as a special case of Flow Matching; generate a digit on request | **Research experiment 4** |
| 18 | Reinforcement learning | Implement Q-learning; balance a pole on a cart (CartPole) with REINFORCE | **Research experiment 5**; **Capstone main results** |
| 19 | AI agents | Write an agent from scratch that uses a calculator and looks things up on Wikipedia, and evaluate it | Homework 19; **Capstone first draft** |
| 20 | Capstone report and course wrap-up | Finish and review your own research report | **Capstone final deliverables** |

Weeks 4, 6, and 14 each have a math workshop of about 2–3 hours, covering vectors and matrices, derivatives and the chain rule, and probability and KL divergence, respectively.

## 4. Week-by-week guide (weeks 1–10)

Each week covers: what you'll learn, the homework, and self-check questions. When you can answer every self-check question in a sentence or two, you've mastered that week.

### Week 1 · Python I: Variables, Containers, Loops, Conditionals

- **What you'll learn**: using Colab; numbers, text, and booleans; lists, tuples, and dictionaries; for loops and if statements; reading error messages.
- **Homework** (about 4 hours): the first 4 lessons of Kaggle Learn Python; extend the grade-sheet analysis from the lecture (each student's average and rank, the standard deviation of each subject); classic beginner problems: palindrome check, vowel count, FizzBuzz, string reversal.
- **Self-check**: what is a list good for storing, and what is a dictionary good for? Why does the first element of a list have index 0? Which line of an error message should you look at first?

### Week 2 · Python II: Functions, Files, NumPy, Plotting

- **What you'll learn**: writing functions; reading and writing files; the shape, indexing, boolean masks, per-axis operations, and broadcasting of NumPy arrays; "an image is just an array"; drawing line plots, bar charts, histograms, and images with Matplotlib.
- **Homework** (about 5 hours): write `word_counts` and `top_k` functions to count word frequencies in Shakespeare's lines; draw a log-log plot of word frequencies (Zipf's law); compute and plot the "average image" of each digit.
- **Self-check**: if you stack 1,797 grayscale 8×8 images together, what is the shape of the array? Along which direction do `axis=0` and `axis=1` each average?

### Week 3 · Python III: Pandas, Debugging, Classes and Objects

- **What you'll learn**: filtering, grouping, and merging tables and handling missing values with Pandas; four debugging methods; classes and objects (think of a "class" as an experimental protocol and an "object" as one particular run of the experiment that follows it); Git basics; running your first classifier with scikit-learn; how AI research maps onto experimental research.
- **Homework** (about 5 hours): exploratory analysis of the Titanic data; write a `TabularDataset` class; Kaggle Learn Pandas.
- **Checkpoint**: at the end of this week, take a 45-minute hands-on Python checkpoint (`03_checkpoint.ipynb`). It's fine if you don't pass everything: go back and review the matching week, do it again on your own a few days later, then move on to week 4.

### Week 4 · Linear Regression and Gradient Descent

- **What you'll learn**: math workshop: vectors, matrices, and matrix multiplication; the four ingredients of supervised learning (data, model, loss, optimization); mean squared error; gradient descent; the learning rate; feature standardization; the normal equation (set the gradient to 0 and solve linear regression in one step); why XᵀX is not invertible when features are duplicated, and how Ridge regularization fixes it.
- **Homework** (about 5 hours): complete the gradient-descent code; compare 5 learning rates; compare with and without standardization; multivariate regression on the California housing data.
- **Self-check**: what happens if the learning rate is too large? Too small? What shape does `(100, 8) @ (8, 1)` produce? When XᵀX is not invertible, what happens with a hand-written `solve`, with `lstsq`, and with Ridge? Why can the parameters still be off even when the test R² is the same?

### Week 5 · Classification, Evaluation, Cross-Validation, and Tree Models

- **What you'll learn**: logistic regression; accuracy, precision, recall, F1, ROC-AUC, the confusion matrix; training/validation/test sets; cross-validation; overfitting and underfitting; regularization; decision trees and random forests; the bias-variance decomposition; gradient-boosted trees (HistGradientBoosting); **data leakage**.
- **Homework** (about 5.5 hours): compare logistic regression, a random forest, and gradient-boosted trees on the Titanic data with 5-fold stratified cross-validation; plot learning curves; run a leakage control experiment; optional: Kaggle's Data Leakage lesson.
- **Self-check**: why can't you look only at accuracy when classes are imbalanced? Why can't multiple records from the same person go separately into the training and test sets? Does bagging mainly reduce bias or variance? Why?

### Week 6 · Unsupervised Learning and the Baseline Ladder

- **What you'll learn**: PCA and k-means, including implementing PCA from scratch and choosing the number of components by reconstruction error; how to use t-SNE/UMAP correctly; math workshop: derivatives, partial derivatives, gradients, and the chain rule, deriving the gradient of logistic regression by hand; representing text with bag-of-words and TF-IDF; building a baseline ladder for IMDB movie-review sentiment classification, from naive Bayes to TF-IDF + logistic regression; the minimal experimental unit; finding the data leakage in a notebook.
- **Homework** (about 5 hours): the effect of the n-gram range on the TF-IDF baseline (3 seeds); learning curves of naive Bayes vs. logistic regression (10 seeds, Ng & Jordan 2001); optional: the effect of the number of PCA components on handwritten-digit classification. **Write your first formal lab-notebook entry.**
- **Self-check**: what can the distance between two clusters on a UMAP plot tell you, and what can't it? What is the computational counterpart of a "controlled variable"? Why does naive Bayes beat logistic regression when there is very little training data? Why must the vocabulary also be fit only on the training subset?

### Week 7 · Neural Networks and micrograd

- **What you'll learn**: neurons and the perceptron; why we need nonlinearity; computational graphs; forward and backward propagation; writing a small automatic-differentiation engine yourself; gradient checking.
- **Homework** (about 7 hours): complete several micrograd operations; pass the gradient tests; train models with different hidden-layer widths. Optional: implement a two-layer network with NumPy matrices.
- **Self-check**: which line of your code is the chain rule? Why are gradients accumulated with `+=`?
- **Tip**: this is one of the hardest weeks of the course, so start the homework early. When you're stuck, first shrink the network to one neuron and one sample and print the intermediate values one by one. If that still doesn't help, ask in Issues.

### Week 8 · PyTorch and the Training Loop

- **What you'll learn**: tensors, autograd, `nn.Module`, loss functions, optimizers, `Dataset` and `DataLoader`; batches and epochs; the training and validation loops. **Capstone kickoff: the bit flip method for choosing a topic.**
- **Homework** (about 6 hours): write a training loop from scratch; train an MLP on MNIST and compare it with logistic regression and a random forest; complete the bit flip worksheet and propose 3 candidate research questions.
- **Self-check**: what are the five core steps of a training loop? What kind of input does `CrossEntropyLoss` expect?

### Week 9 · Optimization, Regularization, and Debugging

- **What you'll learn**: SGD, Momentum, Adam; learning rate and batch size; Dropout, weight decay, early stopping, BatchNorm; training diagnostics, including diagnostic plots that open up the network to read activations and gradients (saturation fraction, grad:data, update:data); scientific vs. nuisance variables; grid search vs. random search (log-scale sampling, the winner's curse); multi-seed statistics. From this week on you may use an AI coding assistant to write code.
- **Homework** (about 7 hours): **Research experiment 1**: "Is a deeper network better on FashionMNIST? Does the conclusion change with small samples?"
- **Self-check**: when comparing different depths, why tune the learning rate separately for each depth? Roughly what should the initial loss be? Why is update:data ≈ 10⁻³ only an order-of-magnitude reference? When you tune just two hyperparameters, how much better is random search than grid search?

### Week 10 · CNNs and Inductive Bias

- **What you'll learn**: convolution, pooling, and inductive bias; classifying CIFAR-10 images with a 2D CNN; error analysis and the ceiling on gains; the train / train-dev / target-dev / human-level error table (bias, variance, data mismatch); measuring distribution shift with corruptions, and batch correction; classifying movie reviews with a 1D CNN (TextCNN); the relationship between kernel width and n-grams; the basic idea of RNNs; ablations.
- **Homework** (about 7 hours): **Research experiment 2**: the effect of kernel width on movie-review classification. **Write a one-page Capstone proposal.**
- **Self-check**: what assumptions does a CNN make about the data? Why can a kernel of width 3 be seen as a "learnable three-word-phrase detector"? Why should you inspect errors only on the train-dev set, not on the target-dev or test set? Why can batch correction win back most of the loss from a contrast shift, but not from blur?

## 5. Week-by-week guide (weeks 11–20)

### Week 11 · Attention and Transformers

- **What you'll learn**: tokens and embeddings; attention is just "a weighted average by similarity"; scaled dot-product attention, masking, and multi-head attention; residual connections, LayerNorm, and positional encoding; building a Transformer encoder yourself.
- **Homework** (about 7 hours): build a Transformer from your own modules and compare it with TextCNN and the TF-IDF baseline on IMDB movie reviews; draw an attention heatmap for one review; compare with and without positional encoding on a sequence-reversal task.
- **Self-check**: without positional encoding, what happens when you shuffle the input order? Why divide by √d?

### Week 12 · Training a Small Language Model

- **What you'll learn**: autoregressive language models and next-token prediction; character-level and subword tokenization; training a small GPT-style model; temperature sampling; perplexity; how to evaluate generated text. **Capstone experiment design self-review**: write up your design following the 8-item checklist, then question it point by point with the reviewer checklist.
- **Homework** (about 7 hours): train a character-level language model on Shakespeare's text and run an ablation (the lecture also switches to a corpus of English names; a Tang poetry corpus is optional); revise your Capstone design document based on your self-review.
- **Self-check**: what does a lower perplexity mean? Which assumption in your Capstone is most likely to make the whole project fail?

### Week 13 · GNNs and Pretraining Concepts

- **What you'll learn**: graphs and message passing; node classification on a citation network (Cora); self-supervised pretraining (the masked-language-model and autoregressive objectives); transfer learning; extracting sentence embeddings with DistilBERT; the three-pass method for reading papers. **Paper replication kickoff** (candidates: Adam, Dropout, a simplified ResNet).
- **Homework** (about 7 hours): an ablation on the number of GNN layers; DistilBERT embeddings vs. the TF-IDF baseline; a paper-reading worksheet and replication plan for the paper you chose.
- **Self-check**: why is a GNN insensitive to the order in which nodes are numbered? Why might the embeddings of a pretrained model help on small data?

### Week 14 · Fine-Tuning Pretrained Models and LoRA

- **What you'll learn**: the differences between linear probing, full fine-tuning, and LoRA; the number of trainable parameters; the risk of overfitting when fine-tuning on small data; math workshop: probability distributions, expectation, likelihood, entropy, and KL divergence, plus the probabilistic interpretation of MSE and L2 regularization (maximum likelihood under Gaussian noise, maximum a posteriori under a Gaussian prior).
- **Homework** (about 7 hours): **Research experiment 3**: compare three adaptation methods on IMDB (the full configuration must run on Colab's T4 GPU); continue the paper replication. Optional: fine-tune a small ViT on CIFAR-10.
- **Self-check**: how is cross-entropy loss related to negative log-likelihood? Why does LoRA cut the number of trainable parameters so much? How is Ridge's α related to the width of the prior? Why is a prior most valuable when data is scarce?

### Week 15 · Autoencoders and VAEs

- **What you'll learn**: autoencoders and latent spaces; VAEs, the reparameterization trick, the ELBO, and the KL weight; sampling from and interpolating in the latent space to generate new handwritten digits; how the choice of loss function (likelihood) affects generation; likelihood as an evaluation metric: binarization, bits/dim, the gap between the ELBO and the true likelihood, and MADE, an autoregressive model whose likelihood can be computed exactly. **Paper replication report**.
- **Homework** (about 7 hours): study the effect of the KL weight on reconstruction and latent-space structure on FashionMNIST; a 2-page replication report.
- **Self-check**: why do we need the reparameterization trick? What happens when the KL weight is too large or too small? Why is BCE on grayscale MNIST not a likelihood? How is a VAE's −ELBO related to its negative log-likelihood?

### Week 16 · Flow Matching

- **What you'll learn**: thinking of generation as "transporting noise into data"; vector fields and Euler integration; the linear probability path; training Flow Matching is really just regression; scaling from 2D distributions to MNIST images. **Capstone baseline self-check**.
- **Homework** (about 6 hours): the effect of the number of sampling steps on generation quality; train Flow Matching on MNIST and propose a hypothesis for improving it.
- **Self-check**: what does the Flow Matching network take as input, and what does it predict? Why is its loss the same kind of problem as linear regression?

### Week 17 · DDPM and Conditional Generation

- **What you'll learn**: the DDPM noising process is another probability path; predicting the noise, the original data, or the velocity are interconvertible, and predicting the noise amounts to estimating the score (denoising score matching); conditional generation and classifier-free guidance; generating a specific digit on request; the idea of "diffusion in latent space."
- **Homework** (about 7 hours): **Research experiment 4**: a controlled comparison of Flow Matching and DDPM; the effect of guidance strength on conditional generation.
- **Self-check**: going from Flow Matching to DDPM, which two places in your code changed? Is stronger guidance always better? Why, for the same pair of data and noise, is ε the same under the FM and DDPM conventions while the score is different?

### Week 18 · Reinforcement Learning

- **What you'll learn**: exploration vs. exploitation in multi-armed bandits (ε-greedy, UCB, Thompson sampling); states, actions, rewards, and the Bellman equation; implementing Q-learning on FrozenLake and auditing it against the exact optimal solution from value iteration; solving CartPole with REINFORCE; reward design and "reward hacking"; (preview) PPO and RLHF, covered in Part 2, weeks 29–30.
- **Homework** (about 7 hours): **Research experiment 5**: a comparison of variance reduction in REINFORCE: no baseline, a moving-average baseline, a baseline plus advantage normalization, and a value-network baseline (5 seeds), and answer "should the baseline see the time step or the state?" **Complete the Capstone main results.**
- **Self-check**: what's an everyday example of the exploration-exploitation trade-off? Why do RL experiments need more random seeds? Why should UCB's exploration coefficient be tuned to the scale of the rewards? Why is the V* computed by value iteration not a success rate?

### Week 19 · AI Agents

- **What you'll learn**: the differences between a single call, a workflow, a tool-calling agent, and an autonomous research agent; tool definitions; writing a ReAct loop from scratch that uses a calculator and looks up Wikipedia summaries (from an offline corpus built into the course, with an optional online lookup); connecting to the real Claude if you have an API key (billed per call), or using the course's mock model (free) if you don't; comparing a workflow and an agent on an evaluation set; failure analysis.
- **Homework** (about 5 hours): complete the evaluation comparison and failure analysis; Capstone ablations and the first draft of the report.
- **Self-check**: when is a fixed workflow better than an agent? How do you know your agent got the answer right?

### Week 20 · Capstone Report and Course Wrap-Up

- **Content**: finalize the 4-page report; review it yourself with the peer-review form (swap reviews if you have a study partner); optionally record a 15-minute talk; course wrap-up and next steps for learning (including Stanford CS229, CS230, CS234, and CS236).
- **Deliverables**: the 4-page report, a reproducible notebook, and your lab notebook; talk slides or a screen recording (optional).

## 6. Capstone guide

**The Capstone is your first independent research project in this course: ask a question about a model or method, and answer it with a reproducible computational experiment that has a baseline, controls, and ablations.** What matters is whether the experimental design is rigorous and whether the conclusions are backed by evidence, not whether the model performs best. A rigorously designed "negative result" is just as good a project.

### 6.1 Milestones

| Week | Milestone | What you need to finish |
| --- | --- | --- |
| 8 | Topic choice | The bit flip worksheet and 3 candidate questions |
| 10 | Proposal | A one-page proposal |
| 12 | Design self-review | An experiment design document (self-reviewed against the 8-item checklist, with a response to each point of your self-review) |
| 16 | Baseline | Baseline results and a data pipeline that runs end to end |
| 18 | Main results | Main experimental results (at least 3 seeds) |
| 19 | Ablations and first draft | Ablations, figures, and a first draft of the report |
| 20 | Final deliverables | The 4-page report, a reproducible notebook, and your lab notebook; a 15-minute talk (optional) |

### 6.2 How to choose a topic: the bit flip method

1. Write down an assumption that is widely taken for granted in your field (for example, "bigger models are better," "pretrained models always beat training from scratch," "data augmentation always helps").
2. Flip it ("with small samples, a simple model trained from scratch may do no worse than a pretrained model").
3. Write down a prediction you can test with an experiment, and what result would refute it.
4. Check feasibility: can you get the data? Will it run on Colab? What's the baseline?

**You can apply the methods from this course to your own lab's data**, but also prepare a backup topic on public data in case your data isn't ready in time.

### 6.3 Suggested topics (public data)

1. Does pretraining help with small data? Vary the IMDB training set from 100 to 5,000 examples and compare DistilBERT, a small Transformer trained from scratch, and TF-IDF.
2. The inductive biases of CNNs vs. ViTs: compare them on CIFAR-10 subsets of different sizes.
3. Robustness to label noise: inject different fractions of wrong labels into FashionMNIST or CIFAR-10.
4. A data-augmentation ablation: which augmentation contributes most to small-sample training on CIFAR-10?
5. The effect of tokenization on a small language model: character-level vs. BPE.
6. The effect of a VAE's β on reconstruction, generation, and latent-space structure.
7. The quality-speed trade-off of Flow Matching vs. DDPM at different numbers of sampling steps.
8. The effect of reward shaping on learning efficiency in MountainCar.
9. GNN depth and oversmoothing: a systematic ablation on Cora, CiteSeer, and PubMed.

### 6.4 Report structure (4 pages)

1. **Introduction**: what the question is, why it matters, and which default assumption you flipped.
2. **Methods**: data and how it was split, models, baselines, independent and controlled variables, metrics, number of seeds.
3. **Results**: a main results figure (with error bars) and a main results table.
4. **Ablations and analysis**: which component drives the result; failure cases.
5. **Discussion and limitations**: the scope in which your conclusions hold; which explanations you haven't ruled out; the next experiments.
6. **Appendix**: how you used AI assistants; how to reproduce your results.

The full template is in `templates/en/capstone_report.md`.

### 6.5 Final self-assessment

1. Score your final report with the research experiment self-assessment rubric from §2.5, citing evidence for each item. Part B of the week 20 homework has a ready-made table, with the grading dimensions of MIT 6.7960's final project as a second reference.
2. Do a full review with the peer-review form (`templates/en/peer_review_form.md`): let the report sit for a day before you review it, and pretend it's a paper someone else submitted. If you have a study partner, swap reviews.
3. "Run all" in a fresh Colab runtime to confirm the notebook runs end to end in one click and that every number in the report can be found in the output.

## 7. Templates and self-study resources

### 7.1 Lab notebook template

```markdown
## Lab-notebook entry #__ · Date: ____
- Research question:
- Hypothesis (expected result, and what result would refute it):
- Independent variable (the only thing changed this time):
- Controlled variables (what stays fixed; which nuisance variables are tuned separately):
- Baseline:
- Data and splits (how leakage is avoided):
- Random seeds:
- Results (numbers: mean ± std; figures: link or embedded image):
- Interpretation:
- Limitations:
- Next steps:
```

### 7.2 Capstone one-page proposal template (week 10)

```markdown
# Title
- Research question (one sentence):
- The default assumption being flipped (bit flip):
- Testable prediction:
- Data (source, size, do you have it yet?):
- Baseline model:
- Expected results and significance:
- Backup topic on public data:
```

### 7.3 Capstone experiment design document template (week 12)

```markdown
# Experiment design
1. Research question and hypothesis
2. Data: source, preprocessing, how it is split (explain how leakage is avoided)
3. Models: the model under test and the baseline ladder
4. Independent variable / controlled variables / nuisance variables tuned separately
5. Evaluation metric (and why you chose it)
6. Number of seeds and statistical method
7. Ablation plan: which component to remove or replace
8. Biggest risk (the assumption most likely to make the project fail) and how you'll test it first
9. Timeline: what gets done in weeks 16, 18, 19, and 20
```

### 7.4 Self-study resources

The course materials cover everything you need. The resources below are for when you want more practice or want to read ahead.

| Module | Resources |
| --- | --- |
| Python | [Software Carpentry: Programming with Python](https://swcarpentry.github.io/python-novice-inflammation/) · [Kaggle Learn](https://www.kaggle.com/learn) · [Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/) · [Rosalind](https://rosalind.info) |
| Classical ML | [Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) · [scikit-learn MOOC](https://inria.github.io/scikit-learn-mooc/) · [ISLP](https://www.statlearning.com) · [Stanford CS229 lecture notes](https://cs229.stanford.edu/main_notes.pdf) |
| Deep learning | [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) · [MIT 6.S191](https://introtodeeplearning.com) · [Dive into Deep Learning](https://d2l.ai) · [UvA DL Tutorials](https://uvadlc-notebooks.readthedocs.io) · [Stanford CS230](https://cs230.stanford.edu/) |
| Transformers and language models | [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) · [Stanford CS336](https://cs336.stanford.edu) (advanced) |
| Generative models | [MIT 6.S184 Flow Matching & Diffusion](https://diffusion.csail.mit.edu) · [Stanford CS236](https://deepgenerativemodels.github.io/) |
| Reinforcement learning | [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course) · [Stanford CS234](https://web.stanford.edu/class/cs234/) |
| AI agents | [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) · [Hugging Face Agents Course](https://huggingface.co/learn/agents-course) |
| Biology applications (Capstone reading) | [TeachOpenCADD](https://projects.volkamerlab.org/teachopencadd/) · [Deep Learning for Molecules & Materials](https://dmol.pub) · [Single-cell Best Practices](https://www.sc-best-practices.org) · [Deep Learning for Biology (O'Reilly)](https://www.oreilly.com/library/view/deep-learning-for/9781098168025/) |
| Research methods | [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) · [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) · [Stanford CS197](https://cs197.stanford.edu) |
