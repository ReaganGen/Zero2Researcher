"""Week 9 self-checks. Usage: from zero2researcher.checks import week09 as ck; ck.init_loss(loss)

Numeric checks accept a reasonable range (training is random, so we never pin a single value);
the ranges for the bug-fix checks come from local measurements (first 2000 FashionMNIST images,
MLP 784-256-10, Adam 1e-3, 3 epochs, batch 64) plus a margin.
torch is imported only inside functions (a few of the training-diagnosis checks need it; the
others only take numbers).
"""
import math

import numpy as np

from .. import tr
from . import report, safe_call


def _in_range(name, value, lo, hi, hint=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(value).__name__}",
                                      f"expected a number, got {type(value).__name__}"))
    if not np.isfinite(v):
        return report(name, False, tr(f"数值不是有限数（{v}），训练大概率发散了",
                                      f"the value is not finite ({v}); training most likely diverged"), hint)
    return report(name, lo <= v <= hi,
                  tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}", f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


# ---------- Diagnosis recipe ----------
def init_loss(loss):
    return _in_range(tr("初始损失（10 类交叉熵）", "initial loss (10-class cross-entropy)"), loss, 2.0, 2.6,
                     tr(f"随机初始化的 10 类分类器初始损失应 ≈ ln(10) = {math.log(10):.4f}；"
                        "默认初始化会略偏高（2.3–2.6 都正常），把最后一层权重乘 0.01 后应收敛到 2.3026。"
                        "明显偏低说明模型在 fit 之前就见过数据或标签；明显偏高说明初始化或损失函数有问题",
                        f"a randomly initialized 10-class classifier should start at a loss of ≈ ln(10) = {math.log(10):.4f}. "
                        "The default initialization lands a bit higher (anything from 2.3 to 2.6 is normal); after multiplying "
                        "the last layer's weights by 0.01 it should come down to 2.3026. Clearly lower means the model saw the "
                        "data or the labels before fitting; clearly higher means something is wrong with the initialization "
                        "or the loss function"))


def overfit_one_batch(final_loss):
    return _in_range(tr("过拟合单个 batch 的最终损失", "final loss when overfitting a single batch"), final_loss, 0.0, 0.05,
                     tr("两三张图、几百步 Adam 之后损失应趋近 0；降不下去说明模型或训练循环有 bug——"
                        "这正是 Karpathy Recipe 的第一道体检",
                        "with two or three images and a few hundred Adam steps the loss should approach 0. If it won't "
                        "go down, the model or the training loop has a bug. This is exactly the first health check "
                        "in Karpathy's Recipe"))


def overfit_gap(train_acc, test_acc):
    name = tr("过拟合复现（train/test gap）", "reproducing overfitting (train/test gap)")
    try:
        tr_acc, te = float(train_acc), float(test_acc)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：train_acc, test_acc", "expected two numbers: train_acc, test_acc"))
    if not (0.80 <= tr_acc <= 1.0):
        return report(name, False, tr(f"训练准确率应明显偏高（≥ 0.80），实际 {tr_acc:.4f}",
                                      f"the training accuracy should be clearly high (≥ 0.80), got {tr_acc:.4f}"),
                      tr("2000 张训练 + 784-512-256-10 的 MLP 训练足够多的 epoch（约 30–40）",
                         "2000 training images + a 784-512-256-10 MLP, trained for enough epochs (about 30–40)"))
    return report(name, tr_acc - te > 0.08,
                  tr(f"train − test gap 应 > 0.08 才算复现了过拟合，实际 {tr_acc - te:.4f}"
                     f"（train {tr_acc:.4f} / test {te:.4f}）",
                     f"the train − test gap should be > 0.08 to count as reproduced overfitting, got {tr_acc - te:.4f} "
                     f"(train {tr_acc:.4f} / test {te:.4f})"),
                  tr("训练集越小、模型越大、epoch 越多，gap 越大；本机实测 gap ≈ 0.15–0.18",
                     "the smaller the training set, the bigger the model, and the more epochs, the larger the gap; "
                     "measured locally: gap ≈ 0.15–0.18"))


# ---------- Planted bugs (fix checks for the 4 bugs) ----------
# Hints only point from "symptom -> what to check next". They **never say what the bug is or how to fix
# it**: inferring the cause from the symptom is exactly what the exercise trains. The full answers live
# only in the symptom cards of the dev-repo notebook. Two levels: the first failure for a given bug gets
# level 1 (read the symptom, narrow it down); the second and later failures get level 2 (one concrete
# diagnostic experiment). Neither level names the bug.
# A function rather than a module-level dict, so tr() picks the language when the hint is shown.
def _bug_hints():
    return {
        "a": (tr("先读修复前的症状：损失停在哪个数附近？和初始损失 ln10 ≈ 2.30 比如何？测试准确率和'闭眼瞎猜'的 0.10 比呢？"
                  "损失几乎不离开初始值，说明模型没学到'输入 → 标签'的关系——先查数据管道，而不是怀疑模型太小",
                  "First read the symptoms before the fix: around what number does the loss sit? How does that compare with "
                  "the initial loss ln10 ≈ 2.30? And the test accuracy, compared with the 0.10 of 'guessing blindly'? "
                  "If the loss barely leaves its initial value, the model hasn't learned the 'input → label' relationship. "
                  "Check the data pipeline first, rather than suspecting the model is too small"),
              tr("诊断实验：在训练循环之前，随手取几个训练样本，把图和它的标签一起画出来/打印出来，看看对不对得上；"
                  "再对照 lecture S3 的体检 ③（与输入无关的基线）——你看到的症状和它像不像？",
                  "Diagnostic experiment: before the training loop, grab a few training examples and plot/print each image "
                  "together with its label. Do they match? Then compare with health check ③ in lecture S3 (the "
                  "input-independent baseline): do the symptoms you see look like that?")),
        "b": (tr("先读修复前的症状：损失不是一路下降，而是先降、再涨、再落（来回震荡）。"
                  "这说明每一步更新的方向或大小随时间出了问题——对照五步核心逐行核对：每次更新用的梯度，是否只来自当前这个 batch？",
                  "First read the symptoms before the fix: the loss doesn't go down steadily; it falls, rises, and falls again "
                  "(it oscillates). That means the direction or size of each update goes wrong over time. Go through the "
                  "five-step core line by line: does the gradient used in each update come only from the current batch?"),
              tr("诊断实验：在第 2 个 batch 调用 step 之前，打印某一层权重 .grad 的范数，"
                  "再只用这个 batch 单独算一次梯度比一比；回想第 7 周 micrograd 里 .grad 是怎么被更新的",
                  "Diagnostic experiment: just before calling step on the 2nd batch, print the norm of one layer's weight .grad, "
                  "then compute the gradient from this batch alone and compare. Remember how .grad was updated in the "
                  "week 7 micrograd")),
        "c": (tr("先读修复前的症状：准确率看起来'差不多'，但最后一个 epoch 的损失远高于正确版本的约 0.47，像撞到了一块地板。"
                  "算一算：如果送进损失函数的 10 个数都被压在 [0, 1] 之间，损失最低能到多少？",
                  "First read the symptoms before the fix: the accuracy looks 'about right', but the loss in the last epoch is "
                  "far above the correct version's ~0.47, as if it hit a floor. Work it out: if the 10 numbers fed into the "
                  "loss function are all squeezed into [0, 1], how low can the loss go?"),
              tr("诊断实验：打印一个 batch 送进 criterion 之前的那 10 个数，看它们的取值范围、每行加起来是多少；"
                  "再查 nn.CrossEntropyLoss 的文档：它期望的输入是什么？",
                  "Diagnostic experiment: print the 10 numbers of one batch just before they go into criterion. What range do "
                  "they take, and what does each row add up to? Then look up the nn.CrossEntropyLoss documentation: what "
                  "input does it expect?")),
        "d": (tr("先读修复前的症状：损失的量级是多少？10 类分类器瞎猜时损失才约 2.3，比瞎猜还差几千倍，"
                  "说明每一步都迈得太远——回想 lecture S1 里 SGD 在峡谷两壁之间来回横跳的样子",
                  "First read the symptoms before the fix: what order of magnitude is the loss? A 10-class classifier that "
                  "guesses blindly has a loss of only about 2.3. Being thousands of times worse than guessing means every "
                  "step goes too far. Remember how SGD bounced back and forth between the canyon walls in lecture S1"),
              tr("诊断实验：只训练前 20 个 iteration，逐步打印损失和第一层权重的最大绝对值，看第几步开始失控；"
                  "再逐个核对优化器的每一个参数的数值",
                  "Diagnostic experiment: train only the first 20 iterations, printing the loss and the largest absolute "
                  "value of the first layer's weights at each step. At which step does it get out of control? Then check "
                  "the value of every single argument of the optimizer")),
    }


_bug_failures = {}


def _bug_hint(which):
    """For one bug: the first failure gets the level-1 hint, later failures get level 2."""
    level = min(_bug_failures.get(which, 0), 1)
    _bug_failures[which] = _bug_failures.get(which, 0) + 1
    return tr(f"（第 {level + 1} 级提示）", f"(level {level + 1} hint) ") + _bug_hints()[which][level]


def _bug_fixed(which, acc):
    name = tr(f"bug {which} 修复后的测试准确率", f"test accuracy after fixing bug {which}")
    try:
        v = float(acc)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(acc).__name__}",
                                      f"expected a number, got {type(acc).__name__}"))
    if np.isfinite(v) and 0.70 <= v <= 0.88:
        return report(name, True)
    msg = (tr(f"数值不是有限数（{v}），训练大概率发散了",
              f"the value is not finite ({v}); training most likely diverged") if not np.isfinite(v)
           else tr(f"期望落在 [0.70, 0.88]（正确版本约 0.77–0.81），实际 {v:.4f}",
                   f"expected a value in [0.70, 0.88] (the correct version gets about 0.77–0.81), got {v:.4f}"))
    return report(name, False, msg, _bug_hint(which))


def bug_a_fixed(acc):
    return _bug_fixed("a", acc)


def bug_b_fixed(acc):
    return _bug_fixed("b", acc)


def bug_c_fixed(acc, final_loss):
    """Before and after fixing bug c the test accuracy may differ by only a few points, so accuracy alone
    hardly reveals it. This check therefore looks at both the accuracy and the average training loss of
    the last epoch (correct version about 0.47, threshold < 1.0)."""
    name = tr("bug c 修复后的最终训练损失", "final training loss after fixing bug c")
    if not _bug_fixed("c", acc):
        return False
    try:
        v = float(final_loss)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入最后一个 epoch 的平均训练损失（float）",
                                      "expected the average training loss of the last epoch (a float)"))
    return report(name, np.isfinite(v) and v < 1.0,
                  tr(f"准确率已在正确范围内，但最终训练损失应 < 1.0（正确版本约 0.47），实际 {v:.4f}"
                     "——这个雷单看准确率发现不了",
                     f"the accuracy is already in the right range, but the final training loss should be < 1.0 "
                     f"(the correct version gets about 0.47), got {v:.4f}. You can't spot this bug from accuracy alone"),
                  _bug_hint("c"))


def bug_d_fixed(acc):
    return _bug_fixed("d", acc)


# ---------- Research experiment 1: depth x data size (checks structure only, not values) ----------
def depth_experiment(results):
    """Expected structure: results[(size, depth)] = {"best_lr": float, "accs": [3 test accuracies],
    "mean": float, "std": float}, with size in {2000, 10000} and depth in {1, 2, 4, 8}."""
    name = tr("深度实验结果结构", "structure of the depth-experiment results")
    if not isinstance(results, dict):
        return report(name, False, tr(f"results 应是 dict，实际是 {type(results).__name__}",
                                      f"results should be a dict, got {type(results).__name__}"))
    expected_keys = {(size, depth) for size in (2000, 10000) for depth in (1, 2, 4, 8)}
    got_keys = set()
    for k in results:
        try:
            got_keys.add((int(k[0]), int(k[1])))
        except (TypeError, ValueError, IndexError):
            return report(name, False, tr(f"键应是 (训练集大小, 深度) 的元组，实际出现 {k!r}",
                                          f"keys should be (training-set size, depth) tuples, found {k!r}"))
    if got_keys != expected_keys:
        missing = sorted(expected_keys - got_keys)
        extra = sorted(got_keys - expected_keys)
        return report(name, False, tr(f"应恰好覆盖 2 种数据量 × 4 种深度；缺 {missing}，多 {extra}",
                                      f"should cover exactly 2 data sizes × 4 depths; missing {missing}, extra {extra}"))
    for k, v in results.items():
        if not isinstance(v, dict) or not {"best_lr", "accs", "mean", "std"} <= set(v):
            return report(name, False,
                          tr(f"results[{k}] 应是含 best_lr / accs / mean / std 的 dict，实际 {v!r}",
                             f"results[{k}] should be a dict with best_lr / accs / mean / std, got {v!r}"))
        accs = list(v["accs"])
        if len(accs) != 3:
            return report(name, False, tr(f"results[{k}]['accs'] 应是 3 个种子的结果，实际 {len(accs)} 个",
                                          f"results[{k}]['accs'] should hold the results of 3 seeds, got {len(accs)}"),
                          tr("同一配置跑 seed 0/1/2 三次——少于 3 个种子无法报告均值±标准差",
                             "run the same configuration three times with seed 0/1/2; with fewer than 3 seeds you "
                             "can't report mean ± standard deviation"))
        if not all(np.isfinite(a) and 0.0 <= a <= 1.0 for a in map(float, accs)):
            return report(name, False, tr(f"results[{k}]['accs'] 里有不在 [0, 1] 的值：{accs}",
                                          f"results[{k}]['accs'] contains values outside [0, 1]: {accs}"))
        m, s = float(np.mean(accs)), float(np.std(accs, ddof=1))
        if abs(float(v["mean"]) - m) > 1e-6:
            return report(name, False, tr(f"results[{k}]['mean'] 与 accs 的均值不一致",
                                          f"results[{k}]['mean'] doesn't match the mean of accs"),
                          "mean, std = experiments.mean_std(accs)")
        # ddof=1 (the course convention) and ddof=0 are both accepted
        if min(abs(float(v["std"]) - s), abs(float(v["std"]) - float(np.std(accs)))) > 1e-6:
            return report(name, False, tr(f"results[{k}]['std'] 与 accs 的标准差不一致",
                                          f"results[{k}]['std'] doesn't match the standard deviation of accs"),
                          "mean, std = experiments.mean_std(accs)")
    return report(name, True)


# ---------- Lecture S3, health check ④: look inside the network (Karpathy's makemore part 3) ----------
# The diagnostics follow makemore_part3_bn.ipynb from karpathy/nn-zero-to-hero (MIT): retain_grad, a
# saturation threshold of 0.97, grad:data and update:data. The ranges come from the measurements in the
# 8a investigation (first 2000 FashionMNIST images, 5 x [Linear(100) (+BN) + Tanh], SGD lr 0.1, batch 32,
# 1000 steps; 3 seeds x CPU / MPS).
def _tiny_tanh_net():
    import torch
    from torch import nn
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 3))


def forward_with_taps(fn):
    """The learner's forward_with_taps(net, x) -> (output, [output of each Tanh layer]); those outputs must
    keep their .grad after backpropagation."""
    import torch
    from torch import nn

    name = tr("带探头的前向 forward_with_taps", "forward pass with taps: forward_with_taps")
    net = _tiny_tanh_net()
    x = torch.randn(8, 6, generator=torch.Generator().manual_seed(1))
    ok, got = safe_call(name, fn, net, x)
    if not ok:
        return False
    if not (isinstance(got, (tuple, list)) and len(got) == 2):
        return report(name, False, tr(f"应返回两个东西 (输出, taps)，实际是 {type(got).__name__}",
                                      f"should return two things (output, taps), got {type(got).__name__}"),
                      tr("函数最后一行：return x, taps", "last line of the function: return x, taps"))
    out, taps = got
    with torch.no_grad():
        h1 = torch.tanh(net[0](x))
        h2 = torch.tanh(net[2](h1))
        want_out = net[4](h2)
    if not isinstance(out, torch.Tensor) or out.shape != want_out.shape or not torch.allclose(out, want_out, atol=1e-6):
        return report(name, False, tr("返回的输出与 net(x) 不一致", "the returned output doesn't match net(x)"),
                      tr("循环里每一层都要执行 x = layer(x)，最后返回走完全部层的 x",
                         "the loop must run x = layer(x) for every layer, and return x after it has passed through all of them"))
    taps = list(taps) if isinstance(taps, (tuple, list)) else None
    n_tanh = sum(isinstance(m, nn.Tanh) for m in net)
    if taps is None or len(taps) != n_tanh:
        got_n = len(taps) if taps is not None else type(got[1]).__name__
        return report(name, False, tr(f"这个测试网络有 {n_tanh} 个 Tanh 层，taps 应有 {n_tanh} 个张量，"
                                      f"实际 {got_n}",
                                      f"this test network has {n_tanh} Tanh layers, so taps should hold {n_tanh} "
                                      f"tensors, got {got_n}"),
                      tr("只在 isinstance(layer, nn.Tanh) 时把 x 存进 taps",
                         "store x in taps only when isinstance(layer, nn.Tanh)"))
    for i, (t, w) in enumerate(zip(taps, (h1, h2))):
        if not isinstance(t, torch.Tensor) or t.shape != w.shape or not torch.allclose(t.detach(), w, atol=1e-6):
            return report(name, False, tr(f"taps[{i}] 不是第 {i + 1} 个 Tanh 层的输出",
                                          f"taps[{i}] is not the output of Tanh layer {i + 1}"),
                          tr("存的应是经过 Tanh 之后的 x（取值在 −1 到 1 之间），不是 Linear 的输出",
                             "store x after the Tanh (values between −1 and 1), not the output of the Linear"))
    no_grad_hint = tr("中间结果（非叶子张量）的 .grad 默认会被丢掉：存进 taps 之前先调用 x.retain_grad()"
                      "（Karpathy 原文的 layer.out.retain_grad()）；也不要存 x.detach()",
                      "the .grad of intermediate results (non-leaf tensors) is thrown away by default: call "
                      "x.retain_grad() before storing x in taps (layer.out.retain_grad() in Karpathy's original). "
                      "Don't store x.detach() either")
    if any(not t.is_leaf and not t.retains_grad for t in taps):     # check the flag first, so reading .grad of a non-leaf tensor doesn't trigger a warning
        return report(name, False, tr("taps 里的张量在反向传播之后不会保留 .grad",
                                      "the tensors in taps won't keep their .grad after backpropagation"), no_grad_hint)
    out.sum().backward()
    if any(t.grad is None for t in taps):
        return report(name, False, tr("反向传播之后 taps 里的张量没有 .grad",
                                      "after backpropagation the tensors in taps have no .grad"), no_grad_hint)
    return report(name, True)


def _ratio_param():
    import torch
    p = torch.nn.Parameter(torch.full((10, 10), 2.0) + torch.arange(100.0).reshape(10, 10) / 100)
    p.grad = torch.linspace(-1, 1, 100).reshape(10, 10) * 0.02
    return p


def _num(v):
    """Number or 0-d tensor -> float (tensors are detached first, so PyTorch doesn't warn)."""
    return float(v.detach()) if hasattr(v, "detach") else float(v)


def diagnostic_stats(saturation, grad_data_ratio, update_data_ratio):
    """The three diagnostics saturation(t), grad_data_ratio(p), update_data_ratio(p, lr), each compared
    with the reference formula."""
    import torch

    name = tr("三个诊断量", "the three diagnostics")
    t = torch.tensor([0.0, 0.5, 0.96, 0.98, -0.99, 1.0, -0.2, 0.97])
    ok, v = safe_call(name, saturation, t)
    if not ok:
        return False
    try:
        v = _num(v)
    except (TypeError, ValueError, RuntimeError):
        return report(name, False, tr(f"saturation 应返回一个数（或 0 维张量），实际是 {type(v).__name__}",
                                      f"saturation should return a number (or a 0-d tensor), got {type(v).__name__}"))
    if not math.isclose(v, 0.375, abs_tol=1e-6):
        hint = tr("(t.abs() > 0.97).float().mean()：取绝对值、严格大于 0.97，再求比例",
                  "(t.abs() > 0.97).float().mean(): take the absolute value, strictly greater than 0.97, then the fraction")
        if math.isclose(v, 0.25, abs_tol=1e-6):
            hint = tr("忘了取绝对值：接近 −1 的输出同样饱和，要用 t.abs()",
                      "you forgot the absolute value: outputs close to −1 are saturated too, so use t.abs()")
        elif math.isclose(v, 0.5, abs_tol=1e-6):
            hint = tr("阈值要严格大于 0.97（Karpathy：t.abs() > 0.97），0.97 本身不算",
                      "the threshold must be strictly greater than 0.97 (Karpathy: t.abs() > 0.97); 0.97 itself doesn't count")
        elif math.isclose(v, 37.5, abs_tol=1e-4) or math.isclose(v, 3.0, abs_tol=1e-6):
            hint = tr("返回比例（0–1 之间），不是百分数或个数：最后用 .float().mean()",
                      "return a fraction (between 0 and 1), not a percentage or a count: finish with .float().mean()")
        return report(name, False, tr(f"saturation 对 [0, 0.5, 0.96, 0.98, −0.99, 1.0, −0.2, 0.97] 应得 0.375，实际 {v:.4f}",
                                      f"saturation of [0, 0.5, 0.96, 0.98, −0.99, 1.0, −0.2, 0.97] should be 0.375, got {v:.4f}"),
                      hint)

    p = _ratio_param()
    want_gd = (p.grad.std() / p.detach().std()).item()
    ok, v = safe_call(name, grad_data_ratio, p)
    if not ok:
        return False
    try:
        v = _num(v)
    except (TypeError, ValueError, RuntimeError):
        return report(name, False, tr(f"grad_data_ratio 应返回一个数（或 0 维张量），实际是 {type(v).__name__}",
                                      f"grad_data_ratio should return a number (or a 0-d tensor), got {type(v).__name__}"))
    if not math.isclose(v, want_gd, rel_tol=1e-4):
        return report(name, False, tr(f"grad_data_ratio 应为 {want_gd:.4g}，实际 {v:.4g}",
                                      f"grad_data_ratio should be {want_gd:.4g}, got {v:.4g}"),
                      tr("梯度的标准差除以参数本身的标准差：p.grad.std() / p.std()（都用标准差，不用均值）",
                         "the standard deviation of the gradient divided by the standard deviation of the parameter "
                         "itself: p.grad.std() / p.std() (standard deviations both times, not means)"))

    lr = 0.1
    want_ud = math.log10((lr * p.grad).std().item() / p.detach().std().item())
    ok, v = safe_call(name, update_data_ratio, p, lr)
    if not ok:
        return False
    try:
        v = _num(v)
    except (TypeError, ValueError, RuntimeError):
        return report(name, False, tr(f"update_data_ratio 应返回一个数（或 0 维张量），实际是 {type(v).__name__}",
                                      f"update_data_ratio should return a number (or a 0-d tensor), got {type(v).__name__}"))
    if not math.isclose(v, want_ud, abs_tol=1e-4):
        hint = tr("Karpathy 的写法：((lr * p.grad).std() / p.std()).log10()",
                  "Karpathy's version: ((lr * p.grad).std() / p.std()).log10()")
        if math.isclose(v, want_ud - math.log10(lr), abs_tol=1e-4):
            hint = tr("忘了乘学习率：分子是这一步的更新量 lr × 梯度，不是梯度本身",
                      "you forgot to multiply by the learning rate: the numerator is this step's update, "
                      "lr × gradient, not the gradient itself")
        elif math.isclose(v, 10 ** want_ud, rel_tol=1e-4):
            hint = tr("忘了取 log10：诊断图的纵轴是 log10(update:data)，参照线在 −3",
                      "you forgot the log10: the diagnostic plot's y-axis is log10(update:data), with the reference line at −3")
        elif math.isclose(v, want_ud * math.log(10), abs_tol=1e-4):
            hint = tr("要用以 10 为底的对数：.log10()，不是自然对数 .log()",
                      "use the base-10 logarithm: .log10(), not the natural log .log()")
        return report(name, False, tr(f"update_data_ratio(p, lr=0.1) 应为 {want_ud:.4f}，实际 {v:.4f}",
                                      f"update_data_ratio(p, lr=0.1) should be {want_ud:.4f}, got {v:.4f}"), hint)
    return report(name, True)


TANH_CONFIGS = ("gain 5/3", "gain 3", "BN + gain 3")


def tanh_diagnostics(diag):
    """diag[name] = {"sat_init": [saturation fractions of the 5 tanh layers], "sat_end": [...],
    "ud": log10(update:data) of shape (steps, number of weight matrices)}, with name one of
    "gain 5/3", "gain 3", "BN + gain 3".

    Measured locally (3 seeds x CPU / MPS): average initial saturation of layers 2-5 is
    6.8-7.3% / 39.7-41.0% / 2.9-3.0%; every BN layer (initial and final) <= 3.7%; log10(update:data)
    of the hidden layers (W2-W5) over the last 100 steps is -2.66 to -2.75 / -2.72 to -2.77 /
    -3.00 to -3.04. All ranges leave a margin of at least 2x."""
    name = tr("体检 ④ 的诊断数字", "health check ④ diagnostic numbers")
    if not isinstance(diag, dict) or not all(k in diag for k in TANH_CONFIGS):
        return report(name, False, tr(f"diag 应是含 {list(TANH_CONFIGS)} 三个键的 dict",
                                      f"diag should be a dict with the three keys {list(TANH_CONFIGS)}"))
    sat, ud = {}, {}
    for k in TANH_CONFIGS:
        d = diag[k]
        try:
            sat[k] = (np.asarray(d["sat_init"], dtype=float), np.asarray(d["sat_end"], dtype=float))
            ud[k] = np.asarray(d["ud"], dtype=float)
        except (KeyError, TypeError, ValueError):
            return report(name, False, tr(f"diag[{k!r}] 应含 sat_init、sat_end、ud 三项",
                                          f"diag[{k!r}] should contain the three entries sat_init, sat_end, and ud"))
        if any(len(v) != 5 for v in sat[k]):
            return report(name, False, tr(f"diag[{k!r}] 的 sat_init / sat_end 应各有 5 个数（5 个 tanh 层）",
                                          f"sat_init / sat_end in diag[{k!r}] should each have 5 numbers (5 tanh layers)"))
        if any(np.any((v < 0) | (v > 1)) for v in sat[k]):
            return report(name, False, tr(f"diag[{k!r}] 的饱和比例应是 0–1 之间的小数，不是百分数",
                                          f"the saturation fractions in diag[{k!r}] should be decimals between 0 and 1, not percentages"))
        if ud[k].ndim != 2 or ud[k].shape[0] < 100 or ud[k].shape[1] < 3 or not np.all(np.isfinite(ud[k])):
            return report(name, False, tr(f"diag[{k!r}]['ud'] 应是 (步数 ≥ 100, 权重矩阵数) 的有限数数组，"
                                          f"实际形状 {ud[k].shape}",
                                          f"diag[{k!r}]['ud'] should be an array of finite numbers with shape "
                                          f"(steps ≥ 100, number of weight matrices), got shape {ud[k].shape}"))
    good, bad = sat["gain 5/3"][0][1:].mean(), sat["gain 3"][0][1:].mean()
    bn = max(sat["BN + gain 3"][0].max(), sat["BN + gain 3"][1].max())
    if not 0.02 <= good <= 0.15:
        return report(name, False, tr(f"gain 5/3 时第 2–5 层的初始饱和比例应在 2%–15%（本机约 7%），实际 {good:.1%}",
                                      f"with gain 5/3 the initial saturation of layers 2–5 should be 2%–15% "
                                      f"(about 7% locally), got {good:.1%}"),
                      tr("检查初始化：权重标准差 = gain / sqrt(fan_in)；饱和的判据是 |t| > 0.97",
                         "check the initialization: weight standard deviation = gain / sqrt(fan_in); the saturation "
                         "criterion is |t| > 0.97"))
    if not bad > 0.25:
        return report(name, False, tr(f"gain 3 时第 2–5 层应大面积饱和（> 25%，本机约 40%），实际 {bad:.1%}",
                                      f"with gain 3 layers 2–5 should be widely saturated (> 25%, about 40% locally), "
                                      f"got {bad:.1%}"),
                      tr("gain 3 的网络应该真的用了 3 倍于 1/sqrt(fan_in) 的标准差",
                         "the gain 3 network should really use a standard deviation 3 times 1/sqrt(fan_in)"))
    if not bn < 0.08:
        return report(name, False, tr(f"加了 BatchNorm 后各层的饱和比例应 < 8%（本机约 3%），实际最大 {bn:.1%}",
                                      f"with BatchNorm every layer's saturation should be < 8% (about 3% locally), "
                                      f"largest got {bn:.1%}"),
                      tr("BatchNorm1d 要放在 Linear 和 Tanh 之间", "BatchNorm1d goes between the Linear and the Tanh"))
    hid = {k: v[-100:, 1:-1].mean() for k, v in ud.items()}      # hidden-layer weights only (drop the first and the last)
    if not -3.3 <= hid["gain 5/3"] <= -2.2:
        return report(name, False, tr(f"gain 5/3 时隐层 log10(update:data) 最后 100 步的均值应在 [−3.3, −2.2]"
                                      f"（本机约 −2.7），实际 {hid['gain 5/3']:.2f}",
                                      f"with gain 5/3 the mean hidden-layer log10(update:data) over the last 100 steps "
                                      f"should be in [−3.3, −2.2] (about −2.7 locally), got {hid['gain 5/3']:.2f}"),
                      tr("分子是 lr × 梯度的标准差，分母是参数本身的标准差，最后取 log10",
                         "the numerator is the standard deviation of lr × gradient, the denominator is the standard "
                         "deviation of the parameter itself, and then you take log10"))
    if not hid["BN + gain 3"] < hid["gain 5/3"] - 0.1:
        return report(name, False, tr(f"BN + gain 3 的隐层 update:data 应明显低于 gain 5/3（本机约 −3.0 vs −2.7），"
                                      f"实际 {hid['BN + gain 3']:.2f} vs {hid['gain 5/3']:.2f}",
                                      f"the hidden-layer update:data of BN + gain 3 should be clearly lower than gain 5/3 "
                                      f"(about −3.0 vs −2.7 locally), got {hid['BN + gain 3']:.2f} vs {hid['gain 5/3']:.2f}"),
                      tr("BatchNorm 让前向不再受权重尺度影响；但权重大了，同样的学习率带来的相对更新就小了",
                         "BatchNorm makes the forward pass independent of the weight scale; but with larger weights, "
                         "the same learning rate gives a smaller relative update"))
    return report(name, True)


# ---------- Lecture S4: grid search vs random search ----------
def log_uniform(fn):
    """The learner's log_uniform(rng, low, high, n): sample n numbers uniformly on a log scale over [low, high]."""
    name = tr("对数均匀采样 log_uniform", "log-uniform sampling: log_uniform")
    ok, x = safe_call(name, fn, np.random.default_rng(0), 1e-4, 1e-1, 20000)
    if not ok:
        return False
    try:
        x = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应返回 n 个数的数组，实际是 {type(x).__name__}",
                                      f"should return an array of n numbers, got {type(x).__name__}"))
    if x.shape != (20000,):
        return report(name, False, tr(f"n = 20000 时应返回 20000 个数，实际形状 {x.shape}",
                                      f"with n = 20000 it should return 20000 numbers, got shape {x.shape}"),
                      "rng.uniform(..., size=n)")
    if not np.all((x >= 1e-4) & (x <= 1e-1)):
        return report(name, False, tr(f"样本应都落在 [1e-4, 1e-1] 内，实际范围 [{x.min():.3g}, {x.max():.3g}]",
                                      f"all samples should fall within [1e-4, 1e-1], got range [{x.min():.3g}, {x.max():.3g}]"),
                      tr("在 log10 尺度上取端点：rng.uniform(np.log10(low), np.log10(high))，再取 10 的幂",
                         "take the endpoints on the log10 scale, rng.uniform(np.log10(low), np.log10(high)), "
                         "then raise 10 to that power"))
    med = float(np.median(x))
    if med > 0.02:
        return report(name, False, tr(f"中位数 {med:.3g} 太大：这是线性均匀采样（中位数约 0.05），九成样本挤在 1e-2 到 1e-1 之间",
                                      f"the median {med:.3g} is too large: this is linear uniform sampling (median about "
                                      f"0.05), with 90% of the samples crowded between 1e-2 and 1e-1"),
                      tr("先在 log10 尺度上均匀采样，再取 10 的幂：10 ** rng.uniform(np.log10(low), np.log10(high), size=n)",
                         "sample uniformly on the log10 scale first, then raise 10 to that power: "
                         "10 ** rng.uniform(np.log10(low), np.log10(high), size=n)"))
    m = float(np.log10(x).mean())
    return report(name, abs(m + 2.5) < 0.05,
                  tr(f"log10 之后的均值应约为 −2.5（区间 [−4, −1] 的中点），实际 {m:.3f}",
                     f"after log10 the mean should be about −2.5 (the midpoint of [−4, −1]), got {m:.3f}"),
                  tr("log10 之后应在 [log10(low), log10(high)] 上均匀分布",
                     "after log10 the samples should be uniform on [log10(low), log10(high)]"))


def best_so_far(fn):
    """The learner's best_so_far(vals): element k is the maximum of the first k trials."""
    name = tr("迄今最好曲线 best_so_far", "best-so-far curve: best_so_far")
    cases = [([0.3, 0.5, 0.4, 0.7, 0.6], [0.3, 0.5, 0.5, 0.7, 0.7]),
             ([0.8, 0.1, 0.2], [0.8, 0.8, 0.8])]
    for vals, want in cases:
        ok, out = safe_call(name, fn, list(vals))
        if not ok:
            return False
        try:
            out = np.asarray(out, dtype=float)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回与输入等长的数组，实际是 {type(out).__name__}",
                                          f"should return an array as long as the input, got {type(out).__name__}"))
        if out.shape != (len(vals),) or not np.allclose(out, want):
            return report(name, False, tr(f"对 {vals} 应得 {want}，实际 {np.round(out, 4).tolist()}",
                                          f"for {vals} the result should be {want}, got {np.round(out, 4).tolist()}"),
                          tr("累积最大值：np.maximum.accumulate(vals)", "a running maximum: np.maximum.accumulate(vals)"))
    return report(name, True)


def search_results(grid_vals, random_bests):
    """grid_vals: validation accuracies of the 16 trials of the 4 x 4 grid; random_bests: the best validation
    accuracy of each random search (16 trials each).

    Measured locally: best grid value 0.7975 (same on CPU and MPS); best values of 5 random searches
    0.7935-0.8045. **We don't check "random beats grid"**: in two dimensions the gap is smaller than the
    seed-to-seed noise, random loses in 15% of 20 repeats, and the result may even flip across platforms."""
    name = tr("网格 vs 随机搜索的结果", "grid vs random search results")
    try:
        g = np.asarray(grid_vals, dtype=float).ravel()
        r = np.asarray(random_bests, dtype=float).ravel()
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数列：grid_vals（16 个）与 random_bests（每次随机搜索的最好值）",
                                      "expected two sequences of numbers: grid_vals (16 of them) and random_bests "
                                      "(the best value of each random search)"))
    if g.size != 16:
        return report(name, False, tr(f"grid_vals 应有 16 个（4 × 4 网格），实际 {g.size} 个",
                                      f"grid_vals should have 16 values (a 4 × 4 grid), got {g.size}"))
    if r.size < 3:
        return report(name, False, tr(f"随机搜索至少重复 3 次（换采样种子），实际 {r.size} 次",
                                      f"repeat the random search at least 3 times (with different sampling seeds), got {r.size}"),
                      tr("只跑一次随机搜索看不出它自己的波动有多大",
                         "a single random search can't show how much it varies on its own"))
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(r))):
        return report(name, False, tr("结果里有非有限数（nan / inf）", "the results contain non-finite numbers (nan / inf)"))
    if not 0.77 <= g.max() <= 0.83:
        return report(name, False, tr(f"网格的最好验证准确率应在 [0.77, 0.83]（本机 0.7975），实际 {g.max():.4f}",
                                      f"the grid's best validation accuracy should be in [0.77, 0.83] (0.7975 locally), "
                                      f"got {g.max():.4f}"),
                      tr("trial 里要用验证集 X_val；3 个 epoch、Adam；weight_decay 传进 train_epochs 了吗？",
                         "trial must use the validation set X_val; 3 epochs, Adam; did you pass weight_decay into train_epochs?"))
    return report(name, bool(np.all((0.75 <= r) & (r <= 0.84))),
                  tr(f"每次随机搜索的最好验证准确率应在 [0.75, 0.84]（本机 0.79–0.81），实际 {np.round(r, 4).tolist()}",
                     f"each random search's best validation accuracy should be in [0.75, 0.84] (0.79–0.81 locally), "
                     f"got {np.round(r, 4).tolist()}"),
                  tr("学习率与权重衰减都要按对数尺度在给定范围里采样",
                     "sample both the learning rate and the weight decay on a log scale within the given ranges"))


# ---------- Exercise E5: diagnosing from the diagnostic plots II ----------
# The settings of the three "mystery runs" live here. The exercise has you look at the plots and make a
# diagnosis first, then reveals them (the reference answers are only in the dev repo).
# A is twice as deep as the reference (10 layers, stated in the exercise) and also differs in its
# initialization (PyTorch default); B and C each differ in exactly one setting (the learning rate).
_MYSTERY = {
    "A": {"depth": 10, "gain": None, "batchnorm": False, "lr": 0.1},
    "B": {"depth": 5, "gain": 5 / 3, "batchnorm": False, "lr": 1.0},
    "C": {"depth": 5, "gain": 5 / 3, "batchnorm": False, "lr": 0.003},
}


def mystery_settings(which):
    """Settings of the exercise E5 mystery runs: returns a copy of {"depth", "gain", "batchnorm", "lr"}
    (gain=None means PyTorch's default initialization)."""
    key = str(which).strip().upper()
    if key not in _MYSTERY:
        raise ValueError(tr(f"只有神秘训练 A、B、C，实际传入 {which!r}",
                            f"there are only mystery runs A, B, and C; got {which!r}"))
    return dict(_MYSTERY[key])


def mystery_fixed(grad_ratio, val_acc):
    """After fixing mystery run A: the ratio of the standard deviations of the activation gradients of the
    first and the last layer at initialization, and the validation accuracy after 1000 steps.

    Measured locally (10 layers, 1000 steps, seeds 0/1/2): before the fix the ratio is about 0.006 with
    validation 0.58-0.66; gain 5/3 gives a ratio of about 2.1 and validation 0.78-0.80; BatchNorm a ratio
    of 2.8-3.2 and validation 0.77-0.82; gain 1 / gain 2 ratios of 0.42 / 3.7 and validation about 0.78;
    gain 3 a ratio of 19 and validation 0.69."""
    name = tr("修好神秘训练 A", "fixing mystery run A")
    try:
        r, a = float(grad_ratio), float(val_acc)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：grad_ratio（第 1 层 / 最后一层）、val_acc",
                                      "expected two numbers: grad_ratio (first layer / last layer) and val_acc"))
    if not (np.isfinite(r) and np.isfinite(a)):
        return report(name, False, tr(f"数值不是有限数（{r}, {a}）", f"the values are not finite ({r}, {a})"))
    if not 0.25 <= r <= 5:
        return report(name, False, tr(f"第 1 层与最后一层激活梯度的标准差之比应在 [0.25, 5]（各层'长得差不多'），实际 {r:.3g}",
                                      f"the ratio of the standard deviations of the first and last layers' activation "
                                      f"gradients should be in [0.25, 5] (the layers 'look about the same'), got {r:.3g}"),
                      tr("比值远小于 1：梯度往回传时逐层萎缩——回想体检 ④ 里哪种初始化让各层的梯度分布相近；"
                         "比值远大于 1：梯度被放大，初始化可能又太大了",
                         "a ratio far below 1 means the gradient shrinks layer by layer as it flows back; recall which "
                         "initialization in health check ④ made the layers' gradient distributions similar. A ratio "
                         "far above 1 means the gradient is amplified, so the initialization may now be too large"))
    return report(name, a > 0.74, tr(f"各层梯度已经平衡，但验证准确率应 > 0.74，实际 {a:.4f}",
                                     f"the layers' gradients are balanced now, but the validation accuracy should be > 0.74, got {a:.4f}"),
                  tr("只改那一处设置（层数保持 10 层）；学习率保持 0.1、训练 1000 步",
                     "change only that one setting (keep 10 layers); keep the learning rate at 0.1 and train for 1000 steps"))
