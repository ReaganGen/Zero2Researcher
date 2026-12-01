"""Week 14 self-checks. Usage: from zero2researcher.checks import week14 as ck; ck.count_params(count_trainable)

For function/class exercises, pass the function or class itself (no parentheses), e.g. ck.lora_init_identity(LoRALinear);
for the other checks, pass the number you computed. Results that depend on training randomness are checked against a
reasonable range (based on runs on the author's machine, plus a margin).

LoRA follows Hu et al. 2021 (arXiv:2106.09685), eq. (3) h = W₀x + BAx, with the scaling described below it in §4.1:
ΔWx is multiplied by α/r (α is a constant independent of r), i.e. h = W₀x + (α/r)·BAx; A ∈ R^{r×d_in} has a Gaussian
initialization and B ∈ R^{d_out×r} is initialized to zero. A LoRA layer is constructed as LoRALinear(base, r, alpha),
where base is the (frozen) nn.Linear it wraps, and the two low-rank matrices are stored as self.A and self.B.
Math workshops 3b/3c use California Housing from week 4 (same 75/25 split, random_state=42, standardized with the
training set): maximum likelihood under Gaussian noise = least squares (the MLE of σ² = training MSE); with a Gaussian
prior w ~ N(0, τ²I) and no prior on the intercept, MAP = Ridge(alpha=σ²/τ²). The checks recompute the reference
solutions internally.
torch is imported only inside functions, so this module can be imported without torch installed.
"""
import functools
import math

import numpy as np

from . import report, safe_call
from .. import tr


def _in_range(name, value, lo, hi, hint=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(value).__name__}",
                                      f"expected a number, got {type(value).__name__}"))
    if not np.isfinite(v):
        return report(name, False, tr(f"数值不是有限数（{v}）", f"the value is not finite ({v})"), hint)
    return report(name, lo <= v <= hi, tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}",
                                          f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


def _as_int(name, value, what=None):
    if what is None:
        what = tr("一个整数", "an integer")
    try:
        f = float(value)
    except (TypeError, ValueError):
        report(name, False, tr(f"应传入{what}，实际是 {type(value).__name__}",
                               f"expected {what}, got {type(value).__name__}"))
        return None
    if not np.isfinite(f) or f != int(f):
        report(name, False, tr(f"应传入{what}，实际是 {value!r}", f"expected {what}, got {value!r}"))
        return None
    return int(f)


def _ref_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------- counting trainable parameters ----------
def count_params(fn):
    """fn(model) -> total number of elements in the trainable parameters (requires_grad=True). Tested on a few partly frozen small models."""
    import torch
    from torch import nn

    name = tr("count_trainable：数可训练参数", "count_trainable (counting trainable parameters)")
    torch.manual_seed(0)
    full = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))           # 55 + 12 = 67
    frozen_first = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
    for p in frozen_first[0].parameters():
        p.requires_grad = False                                                    # only 12 left
    emb = nn.Sequential(nn.Embedding(100, 8), nn.Linear(8, 3))
    emb[0].weight.requires_grad = False                                            # only 27 left
    all_frozen = nn.Linear(4, 4).requires_grad_(False)                             # 0
    cases = [(tr("全部可训练的 10-5-2 MLP", "a fully trainable 10-5-2 MLP"), full),
             (tr("第一层冻结的 10-5-2 MLP", "a 10-5-2 MLP with its first layer frozen"), frozen_first),
             (tr("冻结 Embedding(100, 8) + Linear(8, 3)", "frozen Embedding(100, 8) + Linear(8, 3)"), emb),
             (tr("全部冻结的 Linear(4, 4)", "a fully frozen Linear(4, 4)"), all_frozen)]
    for desc, model in cases:
        ok, got = safe_call(name, fn, model)
        if not ok:
            return False
        ref = _ref_trainable(model)
        n_tensors = sum(1 for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        try:
            got_i = int(got)
        except (TypeError, ValueError):
            return report(name, False, tr(f"{desc}：应返回一个整数，实际是 {got!r}",
                                          f"{desc}: should return an integer, got {got!r}"))
        if got_i != ref:
            hint = tr("对 model.parameters() 里 requires_grad 为 True 的张量求 p.numel() 之和",
                      "sum p.numel() over the tensors in model.parameters() whose requires_grad is True")
            if got_i == total and total != ref:
                hint = tr("你把冻结的参数也数进去了：只数 p.requires_grad 为 True 的",
                          "you counted the frozen parameters too: count only those with p.requires_grad True")
            elif got_i == n_tensors:
                hint = tr("你数的是张量的个数，不是元素个数：每个张量要用 p.numel()",
                          "you counted tensors, not elements: use p.numel() for each tensor")
            return report(name, False, tr(f"{desc}：期望 {ref:,}，实际 {got_i:,}",
                                          f"{desc}: expected {ref:,}, got {got_i:,}"), hint)
    return report(name, True)


def trainable_params(n, model):
    """n: the number of trainable parameters you counted; model: the model in which you froze some layers.

    Checks that n matches the model's actual trainable parameters, that part of the model really is frozen,
    and that the classification head is still trainable."""
    name = tr("冻结后的可训练参数个数", "trainable parameters after freezing")
    got = _as_int(name, n)
    if got is None:
        return False
    try:
        ref = _ref_trainable(model)
        total = sum(p.numel() for p in model.parameters())
    except AttributeError:
        return report(name, False, tr("第二个参数应传入模型本身（nn.Module）",
                                      "the second argument should be the model itself (an nn.Module)"))
    if got != ref:
        return report(name, False, tr(f"模型实际可训练参数 {ref:,}，你数出 {got:,}",
                                      f"the model actually has {ref:,} trainable parameters; you counted {got:,}"),
                      tr("只数 requires_grad 为 True 的参数，并且数的是元素个数（numel），不是张量个数",
                         "count only parameters with requires_grad True, and count elements (numel), not tensors"))
    if ref == total:
        return report(name, False, tr("模型的参数全部可训练——冻结没有生效",
                                      "every parameter of the model is trainable: the freezing didn't take effect"),
                      tr("把要冻结的那些模块里每一个参数的 requires_grad 都设为 False",
                         "set requires_grad = False on every parameter of the modules you want to freeze"))
    head = getattr(model, "classifier", None)
    if head is not None and not any(p.requires_grad for p in head.parameters()):
        return report(name, False, tr("分类头 classifier 也被冻结了——新加的头是随机初始化的，必须训练",
                                      "the classification head (classifier) is frozen too: the new head is randomly "
                                      "initialized, so it must be trained"),
                      tr("冻结的范围是 embeddings 和部分 transformer 层，不包括 pre_classifier / classifier",
                         "freeze the embeddings and some of the transformer layers, not pre_classifier / classifier"))
    return report(name, True)


# ---------- LoRA ----------
def lora_init_identity(cls):
    """cls(base, r, alpha): a LoRA layer wrapping a frozen nn.Linear.

    Checks: (1) at initialization the output is identical to base (B starts at zero); (2) base is frozen; (3) the only
    trainable parameters are A (r, d_in) and B (d_out, r), and A is not all zeros; (4) with a nonzero B the output is
    base(x) + (alpha/r)·x Aᵀ Bᵀ; (5) gradients flow only to A and B; (6) inputs of shape (batch, seq, d_in) work
    (that is what DistilBERT feeds in)."""
    import torch
    from torch import nn

    name = "LoRALinear"
    torch.manual_seed(0)
    d_in, d_out, r, alpha = 12, 7, 4, 8
    base = nn.Linear(d_in, d_out)
    ok, layer = safe_call(name, cls, base, r, alpha)
    if not ok:
        return False
    if not isinstance(layer, nn.Module):
        return report(name, False, tr("LoRALinear 应继承 nn.Module", "LoRALinear should subclass nn.Module"))
    x = torch.randn(5, d_in)
    with torch.no_grad():
        y0 = base(x)
    ok, y = safe_call(name, layer, x)
    if not ok:
        return False
    if tuple(y.shape) != (5, d_out):
        return report(name, False, tr(f"输入 (5, {d_in}) 时输出应为 (5, {d_out})，实际 {tuple(y.shape)}",
                                      f"for an input of shape (5, {d_in}) the output should be (5, {d_out}), got {tuple(y.shape)}"))
    if not torch.allclose(y.detach(), y0, atol=1e-6):
        return report(name, False, tr("初始化时 LoRA 层的输出应与原来的 Linear 完全相同",
                                      "at initialization the LoRA layer's output should be identical to the original Linear's"),
                      tr("B 要零初始化（torch.zeros）：BA = 0，于是 h = W₀x，模型一开始就是预训练模型本身",
                         "initialize B to zero (torch.zeros): then BA = 0, so h = W₀x and the model starts out as "
                         "exactly the pretrained model"))
    if any(p.requires_grad for p in base.parameters()):
        return report(name, False, tr("底层 Linear 的 weight / bias 仍可训练",
                                      "the underlying Linear's weight / bias are still trainable"),
                      tr("在 __init__ 里对 base.parameters() 逐个设 requires_grad = False",
                         "in __init__, set requires_grad = False on each of base.parameters()"))
    A, B = getattr(layer, "A", None), getattr(layer, "B", None)
    if not isinstance(A, nn.Parameter) or not isinstance(B, nn.Parameter):
        return report(name, False, tr("两个低秩矩阵应存为 nn.Parameter：self.A 与 self.B",
                                      "store the two low-rank matrices as nn.Parameter: self.A and self.B"),
                      tr("self.A = nn.Parameter(...)；只有包成 nn.Parameter，优化器才找得到它们",
                         "self.A = nn.Parameter(...); the optimizer can only find them if they are wrapped in nn.Parameter"))
    if tuple(A.shape) != (r, d_in) or tuple(B.shape) != (d_out, r):
        return report(name, False,
                      tr(f"形状应为 A: ({r}, {d_in})、B: ({d_out}, {r})；实际 A {tuple(A.shape)}、B {tuple(B.shape)}",
                         f"the shapes should be A: ({r}, {d_in}), B: ({d_out}, {r}); got A {tuple(A.shape)}, B {tuple(B.shape)}"),
                      tr("照论文写法 A ∈ R^{r×d_in}、B ∈ R^{d_out×r}，ΔW = BA 的形状才和 W₀ (d_out, d_in) 一样",
                         "follow the paper: A ∈ R^{r×d_in}, B ∈ R^{d_out×r}, so that ΔW = BA has the same shape as W₀ (d_out, d_in)"))
    n_train = _ref_trainable(layer)
    if n_train != r * (d_in + d_out):
        return report(name, False, tr(f"可训练参数应只有 A、B 共 {r * (d_in + d_out)} 个，实际 {n_train}",
                                      f"the only trainable parameters should be A and B, {r * (d_in + d_out)} in total; got {n_train}"))
    if torch.count_nonzero(A.detach()) == 0:
        return report(name, False, tr("A 全是 0：B 的梯度 ∝ A x 也会是 0，LoRA 永远学不动",
                                      "A is all zeros: B's gradient ∝ A x is then zero too, so LoRA can never learn"),
                      tr("A 用高斯随机初始化（torch.randn），只有 B 零初始化",
                         "initialize A with Gaussian noise (torch.randn); only B starts at zero"))
    with torch.no_grad():
        B.copy_(torch.randn_like(B))
        y1 = layer(x)
        expected = y0 + (alpha / r) * (x @ A.T @ B.T)
    if not torch.allclose(y1, expected, atol=1e-5):
        return report(name, False, tr("B 非零时输出与 h = W₀x + (alpha/r)·BAx 对不上",
                                      "with a nonzero B, the output doesn't match h = W₀x + (alpha/r)·BAx"),
                      tr("前向 = 原层输出 + 低秩支路；检查三件事：缩放是不是 alpha/r（不是 alpha、也不是 r/alpha），"
                         "低秩支路里先乘 A 再乘 B，以及按 x 是“行向量”的约定该用哪个转置",
                         "forward = original layer's output + low-rank branch. Check three things: the scaling is alpha/r "
                         "(not alpha, not r/alpha); the low-rank branch multiplies by A first and then by B; and which "
                         "transpose you need given that x is a row vector"))
    layer.zero_grad()
    layer(x).sum().backward()
    if A.grad is None or B.grad is None:
        return report(name, False, tr("反向传播之后 A 或 B 没有梯度", "after backpropagation, A or B has no gradient"))
    if base.weight.grad is not None:
        return report(name, False, tr("底层 Linear 的 weight 拿到了梯度——它应该是冻结的",
                                      "the underlying Linear's weight received a gradient: it should be frozen"))
    x3 = torch.randn(2, 3, d_in)
    ok, y3 = safe_call(name, layer, x3)
    if not ok:
        return False
    if tuple(y3.shape) != (2, 3, d_out):
        return report(name, False, tr(f"输入 (2, 3, {d_in}) 时输出应为 (2, 3, {d_out})，实际 {tuple(y3.shape)}",
                                      f"for an input of shape (2, 3, {d_in}) the output should be (2, 3, {d_out}), got {tuple(y3.shape)}"),
                      tr("让低秩支路作用在输入的最后一维（用 @ 对最后一维做矩阵乘法即可），不要假设输入是二维的",
                         "make the low-rank branch act on the input's last dimension (@ multiplies along the last "
                         "dimension), and don't assume the input is 2-D"))
    return report(name, True)


def lora_param_count(n, r, d_in, d_out):
    """A LoRA layer (d_in → d_out, rank r) should have r·(d_in + d_out) parameters."""
    name = tr(f"LoRA 参数个数（r={r}，{d_in}→{d_out}）", f"LoRA parameter count (r={r}, {d_in}→{d_out})")
    got = _as_int(name, n)
    if got is None:
        return False
    ref = r * (d_in + d_out)
    hint = tr("A 是 r×d_in、B 是 d_out×r，没有偏置：r·d_in + d_out·r",
              "A is r×d_in and B is d_out×r, with no bias: r·d_in + d_out·r")
    if got == d_in * d_out:
        hint = tr("这是完整 ΔW（d_out×d_in）的参数量；LoRA 只训练两个低秩因子 A 和 B",
                  "that is the size of the full ΔW (d_out×d_in); LoRA trains only the two low-rank factors A and B")
    return report(name, got == ref, tr(f"期望 {ref:,}，实际 {got:,}", f"expected {ref:,}, got {got:,}"), hint)


# ---------- math workshop 3: Gaussian KL ----------
def _ref_gauss_kl(m1, s1, m2, s2):
    return math.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5


def gaussian_kl(fn):
    """fn(mu1, sigma1, mu2, sigma2) -> KL(N(mu1, sigma1²) ‖ N(mu2, sigma2²)). Note: the arguments are standard deviations."""
    name = tr("两个一维高斯的解析 KL", "closed-form KL between two 1-D Gaussians")
    cases = [(0.0, 1.0, 0.0, 1.0), (1.0, 1.0, 0.0, 1.0), (0.0, 2.0, 0.0, 1.0),
             (0.0, 1.0, 0.0, 2.0), (0.5, 0.3, -1.0, 1.5), (2.0, 0.5, 0.0, 1.0)]
    for m1, s1, m2, s2 in cases:
        ok, got = safe_call(name, fn, m1, s1, m2, s2)
        if not ok:
            return False
        try:
            g = float(got)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个数，实际 {got!r}", f"should return a number, got {got!r}"))
        ref = _ref_gauss_kl(m1, s1, m2, s2)
        if not math.isclose(g, ref, rel_tol=1e-6, abs_tol=1e-6):
            hint = "log(σ₂/σ₁) + (σ₁² + (μ₁−μ₂)²) / (2σ₂²) − 1/2"
            swapped = _ref_gauss_kl(m2, s2, m1, s1)
            as_var = _ref_gauss_kl(m1, math.sqrt(s1), m2, math.sqrt(s2))
            if math.isclose(g, swapped, rel_tol=1e-6, abs_tol=1e-6):
                hint = tr("你算的是 KL(q‖p)：KL 不对称，第一个分布是 p = N(μ₁, σ₁²)",
                          "you computed KL(q‖p): KL is not symmetric, and the first distribution is p = N(μ₁, σ₁²)")
            elif math.isclose(g, as_var, rel_tol=1e-6, abs_tol=1e-6):
                hint = tr("传入的 sigma 是标准差，不是方差：公式里要用 sigma**2",
                          "the sigma passed in is a standard deviation, not a variance: use sigma**2 in the formula")
            return report(name, False,
                          tr(f"KL(N({m1}, {s1}²) ‖ N({m2}, {s2}²)) 应为 {ref:.6f}，实际 {g:.6f}",
                             f"KL(N({m1}, {s1}²) ‖ N({m2}, {s2}²)) should be {ref:.6f}, got {g:.6f}"), hint)
    return report(name, True)


def mc_kl(estimate, exact):
    """The Monte Carlo estimate should be within tolerance of the closed form: |estimate − exact| ≤ 0.02 + 3%·exact."""
    name = tr("KL 的蒙特卡洛估计", "Monte Carlo estimate of KL")
    try:
        est, ex = float(estimate), float(exact)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：蒙特卡洛估计值、解析值",
                                      "pass two numbers: the Monte Carlo estimate and the closed-form value"))
    if not (np.isfinite(est) and np.isfinite(ex)):
        return report(name, False, tr(f"数值不是有限数（估计 {est}，解析 {ex}）",
                                      f"the values are not finite (estimate {est}, closed form {ex})"))
    tol = 0.02 + 0.03 * abs(ex)
    hint = tr("从 p 采样 x，对 log p(x) − log q(x) 求平均；样本数至少几万。"
              "若估计值是负数或偏差很大，检查是不是从 q 采样了，或者把 log 密度的 −log σ 项漏了",
              "sample x from p and average log p(x) − log q(x), using at least tens of thousands of samples. "
              "If the estimate is negative or far off, check whether you sampled from q, or dropped the −log σ term "
              "of the log density")
    return report(name, abs(est - ex) <= tol,
                  tr(f"估计 {est:.4f} 与解析值 {ex:.4f} 相差 {abs(est - ex):.4f}，超过容差 {tol:.4f}",
                     f"the estimate {est:.4f} differs from the closed form {ex:.4f} by {abs(est - ex):.4f}, "
                     f"more than the tolerance {tol:.4f}"), hint)


# ---------- math workshops 3b/3c: MSE = Gaussian negative log-likelihood; Ridge = MAP with a Gaussian prior ----------
@functools.lru_cache(maxsize=1)
def _calhousing_std():
    """Same as lecture 3b (and week 4 S4): 75/25 split (random_state=42), standardized with the training set's mean and
    standard deviation (ddof=0). Returns (X_train_std, y_train); both arrays are read-only."""
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    housing = fetch_california_housing(as_frame=True)
    X_train, _, y_train, _ = train_test_split(housing.data, housing.target, test_size=0.25, random_state=42)
    X_raw, y = X_train.to_numpy(), y_train.to_numpy()
    X = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
    X.flags.writeable = False
    y.flags.writeable = False
    return X, y


def _as_wb_array(w, b, name, d=8):
    """Turn (w, b) into (an array of shape (d,), a float); on failure, print a hint and return None."""
    try:
        w = np.ravel(np.asarray(w, dtype=float))
        b = float(np.ravel(np.asarray(b, dtype=float))[0])
    except (TypeError, ValueError, IndexError):
        report(name, False, tr("w 应是 8 个系数组成的数组，b 应是一个数",
                               "w should be an array of 8 coefficients and b a single number"))
        return None
    if w.shape != (d,):
        report(name, False, tr(f"w 应有 {d} 个系数（每个特征一个），实际 {w.size} 个",
                               f"w should have {d} coefficients (one per feature), got {w.size}"),
               tr("theta 的前 8 个是 w、最后一个是 b（3b 里 theta 还多一个 log σ）",
                  "the first 8 entries of theta are w and the last is b (in 3b, theta also has an extra log σ)"))
        return None
    if not (np.all(np.isfinite(w)) and np.isfinite(b)):
        report(name, False, tr("w 或 b 里有 NaN / inf", "w or b contains NaN / inf"),
               tr("检查 minimize 有没有收敛（打印 res.success 与 res.message）",
                  "check whether minimize converged (print res.success and res.message)"))
        return None
    return w, b


def gaussian_nll(fn):
    """fn(y, y_hat, sigma) -> the per-sample negative log-likelihood when y_i ~ N(y_hat_i, σ²), **averaged over samples**.

    Compared with −scipy.stats.norm.logpdf(y, y_hat, σ).mean() (σ ∈ {1, 0.5, 2}, relative error 1e-9).
    Lecture 3b already derives the formula, so this is a guided exercise in turning a formula into code (the check of
    the affine relation is in the cell after the solution block); on failure it gives only a direction and doesn't
    print the expected value. It detects: summing instead of averaging, dropping ½·log(2πσ²), treating σ as the
    variance, and a flipped sign."""
    from scipy.stats import norm

    name = tr("gaussian_nll：高斯负对数似然", "gaussian_nll (Gaussian negative log-likelihood)")
    rng = np.random.default_rng(9)
    y, y_hat = rng.normal(size=50), rng.normal(size=50)
    for s in (1.0, 0.5, 2.0):
        ok, got = safe_call(name, fn, y.copy(), y_hat.copy(), s)
        if not ok:
            return False
        try:
            g = float(got)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个数（对样本取平均），实际 {type(got).__name__}，形状 {np.shape(got)}",
                                          f"should return a single number (averaged over samples), got "
                                          f"{type(got).__name__} with shape {np.shape(got)}"),
                          tr("最后对所有样本取 np.mean", "finish with np.mean over all samples"))
        want = -norm.logpdf(y, loc=y_hat, scale=s).mean()
        if math.isclose(g, want, rel_tol=1e-9, abs_tol=1e-12):
            continue
        sq = np.mean((y - y_hat) ** 2)
        hint = tr("每个样本：½·log(2πσ²) + (y − ŷ)²/(2σ²)，再对样本取平均",
                  "per sample: ½·log(2πσ²) + (y − ŷ)²/(2σ²), then average over samples")
        if math.isclose(g, want * len(y), rel_tol=1e-9):
            hint = tr("你返回的是求和；本节约定对样本取平均（与 MSE 的口径一致）",
                      "you returned the sum; this section averages over samples (the same convention as MSE)")
        elif math.isclose(g, sq / (2 * s ** 2), rel_tol=1e-9):
            hint = tr("漏了 ½·log(2πσ²) 这一项：σ 固定时它是常数，不影响 w、b 的最优解，但要一起估计 σ 时少不了它",
                      "you dropped the ½·log(2πσ²) term: with σ fixed it's a constant and doesn't change the optimal "
                      "w and b, but you need it when you estimate σ as well")
        elif math.isclose(g, 0.5 * math.log(2 * math.pi * s) + sq / (2 * s), rel_tol=1e-9):
            hint = tr("传入的 sigma 是标准差，不是方差：公式里要用 sigma**2",
                      "the sigma passed in is a standard deviation, not a variance: use sigma**2 in the formula")
        elif math.isclose(g, -want, rel_tol=1e-9):
            hint = tr("符号反了：这是负对数似然，−log p，数值越小越好",
                      "the sign is flipped: this is the negative log-likelihood, −log p, and smaller is better")
        return report(name, False, tr(f"σ = {s} 时与 −log N(y; ŷ, σ²) 的样本平均不一致",
                                      f"with σ = {s}, it doesn't match the sample average of −log N(y; ŷ, σ²)"), hint)
    return report(name, True)


def mle_matches_ols(w, b, sigma2):
    """Lecture 3b: the (w, b, σ²) found by numerically maximizing the Gaussian likelihood should match LinearRegression
    on the standardized training set (atol 1e-5 for w and b; 1e-7 apart on the author's machine), and σ² should equal
    the training MSE (relative error 1e-5; 0.520552 vs 0.520552 on the author's machine)."""
    from sklearn.linear_model import LinearRegression
    name = tr("最大似然 = 最小二乘（CalHousing）", "maximum likelihood = least squares (CalHousing)")
    wb = _as_wb_array(w, b, name)
    if wb is None:
        return False
    w, b = wb
    try:
        s2 = float(sigma2)
    except (TypeError, ValueError):
        return report(name, False, tr("sigma2 应是一个数（σ² 的最大似然估计）",
                                      "sigma2 should be a number (the maximum likelihood estimate of σ²)"))
    X, y = _calhousing_std()
    ols = LinearRegression().fit(X, y)
    gap = max(np.abs(w - ols.coef_).max(), abs(b - ols.intercept_))
    if gap > 1e-5:
        hint = tr("在标准化后的训练集 X_h、y_h 上最小化 gaussian_nll（参数是 w、b、log σ）；"
                  "若 minimize 提前停了，把 gtol 调小、maxiter 调大",
                  "minimize gaussian_nll on the standardized training set X_h, y_h (the parameters are w, b, log σ); "
                  "if minimize stops early, lower gtol and raise maxiter")
        from sklearn.datasets import fetch_california_housing
        from sklearn.model_selection import train_test_split
        housing = fetch_california_housing(as_frame=True)
        X_train, _, y_train, _ = train_test_split(housing.data, housing.target, test_size=0.25, random_state=42)
        if np.allclose(w, LinearRegression().fit(X_train, y_train).coef_, atol=1e-4):
            hint = tr("这是在原始（未标准化）特征上的系数；本节用按训练集均值与标准差标准化后的 X_h",
                      "these are the coefficients on the raw (unstandardized) features; this section uses X_h, "
                      "standardized with the training set's mean and standard deviation")
        return report(name, False, tr(f"与 LinearRegression 的系数（含截距）最大差 {gap:.1e}，应 < 1e-5",
                                      f"the largest difference from LinearRegression's coefficients (intercept included) "
                                      f"is {gap:.1e}; it should be < 1e-5"), hint)
    mse = float(np.mean((y - ols.predict(X)) ** 2))
    if not math.isclose(s2, mse, rel_tol=1e-5):
        hint = tr("σ² 的最大似然估计就是训练集上的 MSE：对 σ² 求导令其为 0 即得",
                  "the maximum likelihood estimate of σ² is just the training MSE: set the derivative with respect "
                  "to σ² to 0 and you get it")
        if math.isclose(s2, math.sqrt(mse), rel_tol=1e-4):
            hint = tr("你传入的是 σ（标准差）；这里要 σ² = exp(2·log σ)",
                      "you passed σ (the standard deviation); this needs σ² = exp(2·log σ)")
        elif math.isclose(s2, math.log(math.sqrt(mse)), rel_tol=1e-4) or math.isclose(s2, math.log(mse), rel_tol=1e-4):
            hint = tr("你传入的是 log σ（优化用的参数）；要换回 σ² = exp(2·log σ)",
                      "you passed log σ (the parameter you optimized); convert it back to σ² = exp(2·log σ)")
        return report(name, False, tr(f"σ² = {s2:.6f}，与训练集 MSE 不一致（相对误差 {abs(s2 / mse - 1):.1e}）",
                                      f"σ² = {s2:.6f} doesn't match the training MSE (relative error {abs(s2 / mse - 1):.1e})"),
                      hint)
    return report(name, True)


def map_equals_ridge(w, b, alpha):
    """Lecture 3c: the MAP (w, b) under a Gaussian prior w ~ N(0, τ²I) (no prior on the intercept) with noise variance
    σ² should match sklearn's Ridge(alpha=σ²/τ²) on the standardized training set (atol 1e-5; ≤ 2e-7 apart on the
    author's machine). alpha is the σ²/τ² you computed."""
    from sklearn.linear_model import LinearRegression, Ridge
    name = tr("MAP（高斯先验）= Ridge", "MAP (Gaussian prior) = Ridge")
    wb = _as_wb_array(w, b, name)
    if wb is None:
        return False
    w, b = wb
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        return report(name, False, tr("alpha 应是一个数：σ² / τ²", "alpha should be a number: σ² / τ²"))
    if not (np.isfinite(a) and a > 0):
        return report(name, False, tr(f"alpha 应是正数，实际 {a}", f"alpha should be positive, got {a}"))
    X, y = _calhousing_std()
    n = len(y)

    def gap_to(alpha_):
        ref = Ridge(alpha=alpha_).fit(X, y)
        return max(np.abs(w - ref.coef_).max(), abs(b - ref.intercept_))

    gap = gap_to(a)
    if gap <= 1e-5:
        return report(name, True)
    hint = tr("负对数后验 = SSE/(2σ²) + ‖w‖²/(2τ²)；两边乘 2σ² 就是 Ridge，α = σ²/τ²，截距不加先验",
              "negative log-posterior = SSE/(2σ²) + ‖w‖²/(2τ²); multiply both sides by 2σ² and you get Ridge with "
              "α = σ²/τ², and no prior on the intercept")
    ols = LinearRegression().fit(X, y)
    s2 = float(np.mean((y - ols.predict(X)) ** 2))       # the lecture's σ² (MLE = training MSE)
    if gap_to(1 / a) <= 1e-5:
        hint = tr("α 写反了：α = σ²/τ²（先验越窄、惩罚越强），不是 τ²/σ²",
                  "α is upside down: α = σ²/τ² (the narrower the prior, the stronger the penalty), not τ²/σ²")
    elif gap_to(a / s2) <= 1e-5:                     # effective α = 1/τ²: SSE/2 + ‖w‖²/(2τ²), or SSE/(2σ²) + ‖w‖²/(2τ²σ²)
        hint = tr("似然项少除了 σ²（或先验项多除了 σ²）：负对数后验 = SSE/(2σ²) + ‖w‖²/(2τ²)",
                  "the likelihood term is missing a division by σ² (or the prior term has an extra one): "
                  "negative log-posterior = SSE/(2σ²) + ‖w‖²/(2τ²)")
    elif gap_to(a / (2 * s2)) <= 1e-5:               # effective α = 1/(2τ²): SSE + ‖w‖²/(2τ²)
        hint = tr("似然项要除以 2σ²：负对数后验 = SSE/(2σ²) + ‖w‖²/(2τ²)",
                  "divide the likelihood term by 2σ²: negative log-posterior = SSE/(2σ²) + ‖w‖²/(2τ²)")
    elif gap_to(a * n) <= 1e-5:
        hint = tr("只给似然项除了 n、先验项没除：要么都除以 n，要么都不除——最优解只取决于两项的比例",
                  "you divided only the likelihood term by n, not the prior term: divide both by n or neither; "
                  "the optimum depends only on the ratio of the two terms")
    else:
        A = np.column_stack([X, np.ones(n)])
        theta = np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ y)
        if max(np.abs(w - theta[:-1]).max(), abs(b - theta[-1])) <= 1e-5:
            hint = tr("截距也加了先验：只有 w 有高斯先验，截距 b 不进 ‖w‖²",
                      "you put a prior on the intercept too: only w has the Gaussian prior; the intercept b stays out of ‖w‖²")
    return report(name, False, tr(f"与 Ridge(alpha={a:.4g}) 的解（含截距）最大差 {gap:.1e}，应 ≤ 1e-5",
                                  f"the largest difference from the Ridge(alpha={a:.4g}) solution (intercept included) "
                                  f"is {gap:.1e}; it should be ≤ 1e-5"), hint)


# ---------- fine-tuning and PEFT ----------
FINETUNE_BANDS = {
    # scaled-down config (train ≤ 500, max_len ≤ 128, ≥ 3 epochs; whether on CPU or GPU): measured on the author's CPU,
    # 500 / 128 / 3 epochs gives 0.766–0.842 (4 seeds), 300 / 96 / 3 epochs gives 0.768–0.786
    "cpu": (0.68, 0.90),
    # full Colab T4 config (train 5000 / max_len 256 / 2 epochs / fp16): not measured yet; the expected 0.88–0.91
    # comes from background research, with a margin from the public model cards (full 25k: 0.907–0.931);
    # tighten after measuring on a T4 before release
    "t4": (0.85, 0.95),
}


def finetune_accuracy(acc, config="cpu"):
    """Test accuracy of full DistilBERT fine-tuning. config="cpu": the scaled-down config (the CPU config of the lecture
    and homework); config="t4": the homework's full Colab T4 config (5000 / 256 / 2 epochs). Each has its own range."""
    if config not in FINETUNE_BANDS:
        return report(tr("DistilBERT 全量微调测试准确率", "DistilBERT full fine-tuning test accuracy"), False,
                      tr(f"config 应是 {sorted(FINETUNE_BANDS)} 之一，实际 {config!r}",
                         f"config should be one of {sorted(FINETUNE_BANDS)}, got {config!r}"))
    lo, hi = FINETUNE_BANDS[config]
    label = tr("CPU 缩小配置", "scaled-down CPU config") if config == "cpu" else tr("T4 正式配置", "full T4 config")
    return _in_range(tr(f"DistilBERT 全量微调测试准确率（{label}）", f"DistilBERT full fine-tuning test accuracy ({label})"),
                     acc, lo, hi,
                     tr("本机 CPU 实测：train 500 / max_len 128 / 3 epochs / AdamW 2e-5 约 0.77–0.84，"
                        "train 300 / max_len 96 约 0.77–0.79（测试集前 500 条）；T4 正式配置预期 0.88 以上（尚未实测）。"
                        "≈0.50 说明没学动：检查训练步数够不够（缩小配置下 1 个 epoch 只有几十步）、学习率是否过小、"
                        "是否每步都清零梯度、评估时是否处于 eval 模式",
                        "measured on the author's CPU: train 500 / max_len 128 / 3 epochs / AdamW 2e-5 gives about "
                        "0.77–0.84, train 300 / max_len 96 about 0.77–0.79 (first 500 test examples); the full T4 config "
                        "is expected to reach 0.88 or more (not measured yet). ≈0.50 means the model didn't learn: check "
                        "that there are enough training steps (one epoch of the scaled-down config is only a few dozen "
                        "steps), that the learning rate isn't too small, that you zero the gradients every step, and "
                        "that the model is in eval mode during evaluation"))


def scratch_lora_accuracy(acc):
    """Test accuracy after plugging your own LoRALinear into DistilBERT (r=4, small CPU config train 300 / max_len 96 / 3 epochs)."""
    return _in_range(tr("从零实现的 LoRA 微调测试准确率", "test accuracy of LoRA implemented from scratch"), acc, 0.62, 0.92,
                     tr("本机 CPU 实测 r=4、alpha=8、AdamW 1e-3、3 epochs 约 0.74（PEFT 同配置约 0.78）。"
                        "≈0.50 说明没学动：检查 add_lora 是否重新打开了分类头的梯度、优化器拿到的是不是 requires_grad 的参数、"
                        "q_lin / v_lin 是否真的被替换成了你的 LoRALinear",
                        "measured on the author's CPU with r=4, alpha=8, AdamW 1e-3, 3 epochs: about 0.74 (PEFT with the "
                        "same config: about 0.78). ≈0.50 means the model didn't learn: check that add_lora turns the "
                        "classification head's gradients back on, that the optimizer gets the parameters with "
                        "requires_grad, and that q_lin / v_lin really were replaced by your LoRALinear"))


METHODS = ("probe", "full", "lora4", "lora16")


def adaptation_experiment(results, n_seeds=None):
    """Structure of research experiment 3's results: results[method] = {"accs": [...], "seconds": [...],
    "trainable": int, "head": int, "lora": int}, method ∈ {"probe", "full", "lora4", "lora16"}.

    Checks the structure and that the parameter accounting adds up: for both LoRA rows head + lora == trainable, and
    the lora part for r=16 is 4 times that for r=4; the probe trains only the head, and full fine-tuning has the most
    trainable parameters. If n_seeds is given, also checks the number of seeds per method."""
    name = tr("研究实验 3 结果结构", "structure of research experiment 3's results")
    if not isinstance(results, dict):
        return report(name, False, tr(f"results 应是 dict，实际是 {type(results).__name__}",
                                      f"results should be a dict, got {type(results).__name__}"))
    if set(results) != set(METHODS):
        return report(name, False, tr(f"键应恰好是 {METHODS}，实际 {sorted(results)}",
                                      f"the keys should be exactly {METHODS}, got {sorted(results)}"))
    for m in METHODS:
        v = results[m]
        need = {"accs", "seconds", "trainable", "head", "lora"}
        if not isinstance(v, dict) or not need <= set(v):
            return report(name, False, tr(f"results['{m}'] 应是含 {sorted(need)} 的 dict",
                                          f"results['{m}'] should be a dict containing {sorted(need)}"))
        accs, secs = list(v["accs"]), list(v["seconds"])
        if not accs or len(accs) != len(secs):
            return report(name, False, tr(f"results['{m}'] 的 accs 与 seconds 应一一对应（每个种子一个），实际 {len(accs)} / {len(secs)}",
                                          f"results['{m}']: accs and seconds should match one to one (one per seed), "
                                          f"got {len(accs)} / {len(secs)}"))
        if n_seeds is not None and len(accs) != n_seeds:
            return report(name, False, tr(f"results['{m}'] 应有 {n_seeds} 个种子的结果，实际 {len(accs)} 个",
                                          f"results['{m}'] should have results for {n_seeds} seeds, got {len(accs)}"))
        if not all(np.isfinite(float(a)) and 0.0 <= float(a) <= 1.0 for a in accs):
            return report(name, False, tr(f"results['{m}']['accs'] 里有不在 [0, 1] 的值：{accs}",
                                          f"results['{m}']['accs'] has values outside [0, 1]: {accs}"))
        if not all(np.isfinite(float(s)) and float(s) > 0 for s in secs):
            return report(name, False, tr(f"results['{m}']['seconds'] 应是正的训练用时（秒）：{secs}",
                                          f"results['{m}']['seconds'] should be positive training times (seconds): {secs}"))
    t = {m: (int(results[m]["trainable"]), int(results[m]["head"]), int(results[m]["lora"])) for m in METHODS}
    for m in ("lora4", "lora16"):
        if t[m][1] + t[m][2] != t[m][0]:
            return report(name, False, tr(f"{m}：head + lora = {t[m][1] + t[m][2]:,}，与 trainable = {t[m][0]:,} 对不上",
                                          f"{m}: head + lora = {t[m][1] + t[m][2]:,}, which doesn't match trainable = {t[m][0]:,}"),
                          tr("PEFT 的 SEQ_CLS 把分类头也设为可训练；按参数名里是否含 'lora_' 拆账",
                             "PEFT's SEQ_CLS also makes the classification head trainable; split the count by whether "
                             "the parameter name contains 'lora_'"))
    if t["lora16"][2] != 4 * t["lora4"][2]:
        return report(name, False, tr(f"LoRA A/B 参数应与 r 成正比：r=16 的 {t['lora16'][2]:,} 应是 r=4 的 {t['lora4'][2]:,} 的 4 倍",
                                      f"the LoRA A/B parameters should scale with r: r=16's {t['lora16'][2]:,} "
                                      f"should be 4 times r=4's {t['lora4'][2]:,}"))
    if t["probe"][2] != 0 or t["probe"][0] != t["probe"][1]:
        return report(name, False, tr(f"探针只训练分类头：trainable 应等于 head、lora 应为 0，实际 {t['probe']}",
                                      f"the probe trains only the classification head: trainable should equal head "
                                      f"and lora should be 0, got {t['probe']}"))
    if not t["full"][0] > max(t[m][0] for m in ("probe", "lora4", "lora16")):
        return report(name, False, tr("全量微调的可训练参数应最多（约 6700 万）",
                                      "full fine-tuning should have the most trainable parameters (about 67 million)"))
    return report(name, True)


HEAD_MODULE_NAMES = ("classifier", "score")   # names of the classification heads PEFT puts in modules_to_save for SEQ_CLS by default (matched by suffix)


def _is_head_param(name):
    parts = name.split(".")
    return any(p.endswith(h) for p in parts for h in HEAD_MODULE_NAMES)


def peft_accounting(total, head, ab, model=None):
    """Splitting the PEFT trainable parameters: total (the trainable count from print_trainable_parameters) = head
    (classification head) + ab (LoRA A/B).

    You must also pass the PEFT model itself: the check recounts independently from model.named_parameters() (trainable
    parameters whose name contains "lora_" count as A/B; trainable parameters whose name contains a head module name
    (classifier / pre_classifier / score) count as head; total is compared with PEFT's get_nb_trainable_parameters()),
    then compares each of your three numbers."""
    name = tr("LoRA 可训练参数拆账", "LoRA trainable-parameter accounting")
    vals = []
    for label, v in (("total", total), ("head", head), ("ab", ab)):
        iv = _as_int(name, v, tr(f"整数（{label}）", f"an integer ({label})"))
        if iv is None:
            return False
        vals.append(iv)
    t, h, a = vals
    if model is None:
        return report(name, False, tr("还要把 PEFT 模型本身传进来，自查才能独立重数一遍",
                                      "also pass the PEFT model itself, so the check can recount independently"),
                      "ck.peft_accounting(total, head, ab, peft_model)")
    try:
        named = list(model.named_parameters())
    except AttributeError:
        return report(name, False, tr("第四个参数应是 PEFT 包装后的模型（nn.Module）",
                                      "the fourth argument should be the PEFT-wrapped model (an nn.Module)"))
    ref_ab = sum(p.numel() for n, p in named if p.requires_grad and "lora_" in n)
    ref_head = sum(p.numel() for n, p in named if p.requires_grad and "lora_" not in n and _is_head_param(n))
    ref_total = sum(p.numel() for n, p in named if p.requires_grad)
    if hasattr(model, "get_nb_trainable_parameters"):          # this is what print_trainable_parameters prints
        ref_total = int(model.get_nb_trainable_parameters()[0])
    all_params = sum(p.numel() for _, p in named)
    if ref_head + ref_ab != ref_total:
        return report(name, False,
                      tr(f"模型里除了 LoRA A/B（{ref_ab:,}）和分类头（{ref_head:,}）还有别的可训练参数，合计 {ref_total:,}",
                         f"besides LoRA A/B ({ref_ab:,}) and the classification head ({ref_head:,}), the model has other "
                         f"trainable parameters, {ref_total:,} in total"),
                      tr("PEFT 包装后，身体应全部冻结；检查是否在 get_peft_model 之后又手动打开了别的参数",
                         "after PEFT wrapping, the whole body should be frozen; check whether you turned other "
                         "parameters back on by hand after get_peft_model"))
    if t != ref_total:
        hint = tr("total 应是 print_trainable_parameters 报的 trainable 数：只数 requires_grad 为 True 的参数",
                  "total should be the trainable count reported by print_trainable_parameters: count only parameters "
                  "with requires_grad True")
        if t == all_params or t >= 10 * ref_total:
            hint = tr("你把冻结的参数也数进去了：拆账只看 requires_grad 为 True 的参数",
                      "you counted the frozen parameters too: the accounting looks only at parameters with requires_grad True")
        return report(name, False, tr(f"total = {t:,}，但这个模型的可训练参数是 {ref_total:,}",
                                      f"total = {t:,}, but this model has {ref_total:,} trainable parameters"), hint)
    if a != ref_ab:
        return report(name, False, tr(f"ab = {a:,}，但名字含 'lora_' 的可训练参数是 {ref_ab:,}",
                                      f"ab = {a:,}, but the trainable parameters whose names contain 'lora_' number {ref_ab:,}"),
                      tr("按参数名分组：带 'lora_' 的（lora_A、lora_B）算 A/B",
                         "group by parameter name: those containing 'lora_' (lora_A, lora_B) count as A/B"))
    if h != ref_head:
        hint = tr("task_type=SEQ_CLS 时 PEFT 会把分类头（pre_classifier、classifier）放进 modules_to_save 一起训练；"
                  "head 只算这些可训练的分类头参数",
                  "with task_type=SEQ_CLS, PEFT puts the classification head (pre_classifier, classifier) in "
                  "modules_to_save and trains it too; head counts only these trainable head parameters")
        if h > ref_head:
            hint = tr("head 数多了：别把冻结的原始分类头副本（original_module）或身体参数算进去，只数 requires_grad 为 True 的",
                      "head is too large: don't count the frozen copy of the original head (original_module) or body "
                      "parameters; count only those with requires_grad True")
        return report(name, False, tr(f"head = {h:,}，但可训练的分类头参数是 {ref_head:,}",
                                      f"head = {h:,}, but the trainable classification-head parameters number {ref_head:,}"),
                      hint)
    return report(name, True)
