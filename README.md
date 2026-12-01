<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/en/hero-dark.svg">
  <img alt="Zero2Researcher — From zero programming to beginning AI researcher. An open, self-paced course in 20 weeks and 7 stages." src="assets/en/hero-light.svg" width="100%">
</picture>

<p align="center">English · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  An open, 20-week self-study course: start with no programming background,<br>
  and finish by running a reproducible AI experiment of your own, with baselines, controls, and ablations.
</p>

<p align="center">
  <a href="#getting-started">Getting started</a> &nbsp;·&nbsp;
  <a href="#course-map">Course map</a> &nbsp;·&nbsp;
  <a href="#how-the-course-works">How the course works</a> &nbsp;·&nbsp;
  <a href="LEARNING_GUIDE.md">Learning Guide</a>
</p>

<br>

Zero2Researcher is written for lab biologists who have never programmed. You don't need to know how to code, and you don't need formal training in linear algebra or probability. The habits you've built at the bench (forming hypotheses, setting up controls, running replicates, watching for contamination) are exactly what AI research needs most.

The whole course uses the classic datasets of AI teaching (Iris, Titanic, MNIST, CIFAR-10, IMDB reviews, Tiny Shakespeare, Cora, CartPole, ...), so the material itself needs no biology background. Biology comes in at the end, in the Capstone, where you can apply what you've learned to your own lab's data.

- **Format**: 60 Jupyter notebooks, one lecture, one set of exercises, and one homework each week; self-check functions tell you right away whether your results are correct.
- **Length**: 20 weeks. The lectures and exercises take about 172 hours, plus 4–8 hours of homework a week.
- **Setup**: Google Colab, so all you need is a browser; the full experiments in week 14 run on Colab's free T4 GPU.
- **What you'll produce**: 5 research experiments, 1 paper replication, and a Capstone research project that goes from choosing a topic to a 4-page report.

## Getting started

1. Open the **[week 1 lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week01/01_lecture.ipynb)** and run the first cell. It installs the course toolkit, `zero2researcher`.
2. In Colab, choose "File → Save a copy in Drive", and from then on work in your own copy.
3. Read through the [Learning Guide](LEARNING_GUIDE.md). It covers the weekly rhythm, the rules for AI coding assistants, the self-assessment rubrics, and the Capstone guide.

<details>
<summary>Run it locally</summary>
<br>

You need Python 3.10 or newer (the course is tested on 3.12).

```bash
git clone https://github.com/ReaganGen/Zero2Researcher.git
cd Zero2Researcher
python -m pip install -e . jupyterlab torch torchvision
jupyter lab notebooks/en
```

PyTorch and torchvision are needed from week 7 on. PyTorch Geometric, transformers, PEFT, Gymnasium, and the Anthropic SDK, used in weeks 13, 14, 18, and 19, are installed as needed in the first cell of the notebooks that use them. Datasets downloaded at runtime are cached in `~/.cache/zero2researcher`; set the environment variable `Z2R_DATA` to change the location.

</details>

## Course map

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/en/course-map-compact-dark.svg">
  <source media="(max-width: 600px)" srcset="assets/en/course-map-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/en/course-map-dark.svg">
  <img alt="Course map: weeks 1–12 are the core, covering Python and data, classical machine learning, deep learning foundations, and CNNs and Transformers in turn; weeks 13–20 are the extension, covering pretraining, replication, and VAEs, then generative models, then reinforcement learning and agents. The Capstone track starts with choosing a topic in week 8 and runs through the proposal, design self-review, baseline, main results, and first draft to the final report in week 20." src="assets/en/course-map-light.svg" width="100%">
</picture>

| Week | Topic | Research step | Notebooks |
| :-- | :-- | :-- | :-- |
| 1 | Python I: variables, containers, loops | — | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week01/01_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week01/01_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week01/01_homework.ipynb) |
| 2 | Python II: functions, files, NumPy, plotting | — | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week02/02_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week02/02_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week02/02_homework.ipynb) |
| 3 | Python III: Pandas, debugging, classes | Python checkpoint | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week03/03_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week03/03_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week03/03_homework.ipynb) · [Checkpoint](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week03/03_checkpoint.ipynb) |
| 4 | Linear regression and gradient descent | Math workshop 1 | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week04/04_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week04/04_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week04/04_homework.ipynb) |
| 5 | Classification, evaluation, cross-validation, tree models | Data leakage in depth | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week05/05_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week05/05_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week05/05_homework.ipynb) |
| 6 | Unsupervised learning and the baseline ladder | First lab-notebook entry · Math workshop 2 | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week06/06_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week06/06_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week06/06_homework.ipynb) |
| 7 | Neural networks and micrograd | Gradient checking | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week07/07_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week07/07_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week07/07_homework.ipynb) |
| 8 | PyTorch and the training loop | Capstone topic choice | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week08/08_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week08/08_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week08/08_homework.ipynb) |
| 9 | Optimization, regularization, and debugging | Research experiment 1 | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week09/09_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week09/09_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week09/09_homework.ipynb) |
| 10 | CNNs and inductive bias | Research experiment 2 · Capstone proposal | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week10/10_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week10/10_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week10/10_homework.ipynb) |
| 11 | Attention and Transformers | Positional-encoding test | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week11/11_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week11/11_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week11/11_homework.ipynb) |
| 12 | Training a small language model | Capstone design self-review | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week12/12_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week12/12_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week12/12_homework.ipynb) |
| 13 | GNNs and pretraining concepts | Paper replication kickoff | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week13/13_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week13/13_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week13/13_homework.ipynb) |
| 14 | Fine-tuning pretrained models and LoRA | Research experiment 3 · Math workshop 3 | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week14/14_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week14/14_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week14/14_homework.ipynb) |
| 15 | Autoencoders and VAEs | Replication report | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week15/15_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week15/15_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week15/15_homework.ipynb) |
| 16 | Flow Matching | Capstone baseline | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week16/16_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week16/16_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week16/16_homework.ipynb) |
| 17 | DDPM and conditional generation | Research experiment 4 | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week17/17_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week17/17_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week17/17_homework.ipynb) |
| 18 | Reinforcement learning | Research experiment 5 · Capstone main results | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week18/18_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week18/18_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week18/18_homework.ipynb) |
| 19 | AI agents | Capstone first draft | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week19/19_lecture.ipynb) · [Exercises](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week19/19_exercises.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week19/19_homework.ipynb) |
| 20 | Capstone report and course wrap-up | Final report | [Lecture](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week20/20_lecture.ipynb) · [Homework](https://colab.research.google.com/github/ReaganGen/Zero2Researcher/blob/main/notebooks/en/week20/20_homework.ipynb) |

## How the course works

**Three notebooks a week.** The lecture (`lecture`) has four sections, S1–S4. It explains the principles first, then leaves the key code for you to write as you follow along. The exercises (`exercises`) and homework (`homework`) apply the same methods to new problems. Every cell that says `# Write your code here` is yours to complete.

**Self-checks instead of grading.** Every problem is followed by a check cell. It doesn't just say right or wrong; it points to where the mistake most likely is. Here it is catching the most common bug when you write micrograd in week 7:

```text
ck.gradient_reuse(Value)
❌ Gradient accumulation for a reused node: after b = a + a, a.grad should be 2, got 1.0
   Hint: assigning with = in _backward overwrites the gradient that arrived along the other path. When the same node is used several times, the gradients from every path must add up (+=)
```

The lectures, exercises, and homework come with no answer keys: the check cell tells you whether you're right, and the hint tells you what to look at next.

**Learn every model three times.** First run a ready-made implementation and see the result, then implement its core yourself from scratch, and finally modify it and run a controlled experiment.

**Run computational experiments the way you run wet-lab experiments.** From week 6 on, every research-style homework is a "minimal experimental unit": one baseline, one controlled change, multiple random seeds, with the results written up in your lab notebook. For the first 8 weeks you don't use an AI coding assistant to write code. From week 9 on you can, but every homework includes a written code walkthrough, and then you explain it to yourself once more.

## Research habits

- **Beat the baseline first.** The TF-IDF + logistic regression baseline built in week 6 (0.867 test accuracy on IMDB) stays with you through week 14. With 5,000 training reviews, a TextCNN and a Transformer trained from scratch, and a DistilBERT linear probe, all fail to beat it. The course analyzes this as a real result instead of working around it.
- **Conclusions must survive the random seed.** Every comparison uses at least 3 seeds; reinforcement learning uses 5, because it varies far more from seed to seed.
- **Change one thing at a time.** In week 17, Flow Matching and DDPM use the same network and the same training budget, and differ in only two places: the probability path and the prediction target.
- **Replicate before you ask questions.** In weeks 13–15 you pick one of three classic papers (Adam, Dropout, ResNet), replicate one of its figures or tables, and quantify how your results differ from the original.
- **Getting the API to work isn't research.** In week 19, the agent is compared with a fixed-step workflow on 20 questions with known answers, followed by a failure analysis of every miss.
- **A negative result is still a result.** The Capstone is judged on whether the evidence supports the conclusions, not on whether the score is the highest.

## Sources and acknowledgments

Every implementation is modeled on a public, well-tested tutorial or paper, and the key numbers match the original wherever possible. Thanks to the authors for making them openly available.

| Week | Implementation | Based on |
| :-- | :-- | :-- |
| 4 | Normal equation and Ridge | NumPy, the [`np.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) documentation example; scikit-learn User Guide [1.1 Linear Models](https://scikit-learn.org/stable/modules/linear_model.html) |
| 5 | Bias-variance decomposition and gradient-boosted trees | scikit-learn examples [Single estimator versus bagging](https://scikit-learn.org/stable/auto_examples/ensemble/plot_bias_variance.html) and [Comparing Random Forests and Histogram Gradient Boosting](https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_hist_grad_boosting_comparison.html) |
| 6 | Learning curves of naive Bayes vs. logistic regression | Ng & Jordan, [On Discriminative vs. Generative Classifiers](https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html) (NIPS 2001); scikit-learn User Guide [1.9 Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) |
| 7 | Scalar automatic-differentiation engine | Andrej Karpathy, [micrograd](https://github.com/karpathy/micrograd) |
| 8 | PyTorch training loop | Official PyTorch tutorial, [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) |
| 9 | Optimizers, initialization, training diagnostics, and random search | Phillip Lippe, [UvA DL Tutorial 4](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial4/Optimization_and_Initialization.html); Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) and [makemore part 3](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part3_bn.ipynb); Google, [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook); Bergstra & Bengio 2012 |
| 10 | CIFAR-10 CNN, error analysis and distribution shift, TextCNN | Official PyTorch tutorial, [Training a Classifier](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html); Hendrycks & Dietterich 2019 (CIFAR-10-C, code at [hendrycks/robustness](https://github.com/hendrycks/robustness)); Kim 2014 |
| 11 | Attention and the Transformer encoder | Phillip Lippe, [UvA DL Tutorial 6](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/tutorial6/Transformers_and_MHAttention.html) |
| 12 | Bigram model and character-level GPT | Karpathy, [makemore](https://github.com/karpathy/makemore) and [ng-video-lecture](https://github.com/karpathy/ng-video-lecture) (`gpt.py`) |
| 13 | Graph convolutional network | Official [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) tutorials; Kipf & Welling 2017 |
| 14 | Fine-tuning and LoRA | Hugging Face, [Text classification](https://huggingface.co/docs/transformers/tasks/sequence_classification); Hu et al. 2021; [PEFT](https://github.com/huggingface/peft) |
| 15 | Variational autoencoder and MADE | [pytorch/examples](https://github.com/pytorch/examples/tree/main/vae); Kingma & Welling 2013; Germain et al. 2015 ([MADE](https://arxiv.org/abs/1502.03509)); Burda et al. 2016 ([IWAE](https://arxiv.org/abs/1509.00519)) |
| 16⁠–⁠17 | Flow Matching, DDPM, and classifier-free guidance | MIT 6.S184 [lecture notes](https://diffusion.csail.mit.edu/) and [labs](https://github.com/eje24/iap-diffusion-labs) (Holderrieth & Erives); Ho, Jain & Abbeel 2020; Ho & Salimans 2022; Song & Ermon 2019 (score) |
| 18 | Bandits, Q-learning, value iteration, REINFORCE | Sutton & Barto, *Reinforcement Learning*, chapters 2 and 4; Hugging Face, [Deep RL Course](https://huggingface.co/learn/deep-rl-course) Units 2 and 4; Russo et al. 2017 ([Thompson sampling](https://arxiv.org/abs/1707.02038)); OpenAI, [Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) Part 3 (value baselines) |
| 19 | ReAct agent | Anthropic, [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents); Yao et al. 2023 |

For the sources, copyright notices, and licenses of adapted third-party code and of the data shipped with the toolkit, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Repository layout

| Path | Contents |
| :-- | :-- |
| [`notebooks/en/`](notebooks/en), [`notebooks/zh/`](notebooks/zh) | Notebooks for the released weeks, in English and Chinese, organized by week: `weekNN/NN_lecture`, `NN_exercises`, `NN_homework` |
| [`zero2researcher/`](zero2researcher) | The course toolkit (shared by both languages): data loading, self-check functions, multi-seed statistics, and helper code for generative models and agents |
| [`templates/en/`](templates/en), [`templates/zh/`](templates/zh) | Templates in English and Chinese: lab notebook, paper-reading worksheet, replication plan and report, Capstone report, peer-review form |
| [`LEARNING_GUIDE.md`](LEARNING_GUIDE.md), [`学习指南.md`](学习指南.md) | The Learning Guide in English and Chinese: how to study, the week-by-week guide, self-assessment rubrics, and the Capstone guide |
| [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | Sources and licenses of third-party code and data |
| [`LICENSE`](LICENSE), [`LICENSE-CONTENT.md`](LICENSE-CONTENT.md) | Licenses for the course code (MIT) and the course content (CC BY-NC-SA 4.0) |

## Status

- All 20 weeks are out.
- The solution version of every notebook has been run end to end in strict mode on a local CPU (Python 3.12), and the toolkit's self-check functions are covered by unit tests.
- The notebooks haven't yet been tested one by one in Colab. The scaled-up GPU configurations (weeks 10, 12, 14, and 16–17) and the run times of the three week 13 replication candidates still need to be measured, and the full week 19 evaluation against the real Claude hasn't been run yet.

## Feedback and contributing

If you find a mistake, get stuck on a step, or have a suggestion, please [open an Issue](https://github.com/ReaganGen/Zero2Researcher/issues) and include the notebook name, the cell's location, and the full error message.

This repository is generated automatically from a private development repository (where the source notebooks with solutions and the tests live), so it doesn't accept pull requests directly. Describe the problem clearly in an Issue, and the fix will appear in the next release.

## License

- **Code**: the course toolkit `zero2researcher/` and the code cells in the notebooks are licensed under [MIT](LICENSE).
- **Course content**: the text and figures in the notebooks, the Learning Guide, the templates, this README, and the images in `assets/` are licensed under [CC BY-NC-SA 4.0](LICENSE-CONTENT.md). You're free to study, share, and adapt them, as long as you give credit, don't use them commercially, and release adapted works under the same license.
- **Third-party content**: adapted third-party code and the data shipped with the toolkit are under their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
