"""Week 15 self-checks. Usage: from zero2researcher.checks import week15 as ck; ck.reparameterize(reparameterize)

For function exercises, pass the function itself (no parentheses), e.g. ck.vae_kl(vae_kl); for the other checks, pass
the number you computed.
Conventions follow pytorch/examples/vae (BSD-3-Clause, https://github.com/pytorch/examples/tree/main/vae ):
the encoder outputs mu and logvar = log σ²; reparameterization z = mu + exp(0.5·logvar)·eps;
KL term = −½·Σ(1 + logvar − mu² − exp(logvar)) (Kingma & Welling 2013, appendix B), summed over the batch and all
latent dimensions.
End of S3, "likelihood as an evaluation metric": MNIST is first stochastically binarized (Salakhutdinov & Murray 2008),
and the VAE and MADE (Germain et al. 2015, eqs. (8)(9)(11), natural ordering, 784-500-784 + direct connections) are
compared on the same 0/1 data with the same Bernoulli likelihood; bits/dim = nats ÷ (784·ln 2);
the importance-weighted estimate follows Burda et al. 2016.
The numeric ranges are based on runs on the author's machine (see each function's docstring) plus a margin. torch is
imported only inside functions.
"""
import math

import numpy as np

from . import report, safe_call
from .. import tr

BETAS = (0.1, 1, 4)
N_SEEDS = 3


def _in_range(name, value, lo, hi, hint=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(value).__name__}",
                                      f"expected a number, got {type(value).__name__}"))
    if not np.isfinite(v):
        return report(name, False, tr(f"数值不是有限数（{v}），训练大概率发散了",
                                      f"the value is not finite ({v}); training most likely diverged"), hint)
    return report(name, lo <= v <= hi, tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}",
                                          f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


# ---------- reparameterization, KL, interpolation ----------
def reparameterize(fn):
    """fn(mu, logvar) -> z. Checks the shape, the statistics (mean ≈ mu, standard deviation ≈ exp(0.5·logvar)),
    differentiability, and that every call draws fresh noise."""
    import torch

    name = tr("重参数化 reparameterize", "reparameterize (reparameterization)")
    torch.manual_seed(0)
    n = 20000
    mu0 = torch.tensor([0.0, 2.0, -1.0])
    std0 = torch.tensor([1.0, 0.5, 2.0])
    mu = mu0.repeat(n, 1).requires_grad_()
    logvar = (2 * std0.log()).repeat(n, 1).requires_grad_()
    ok, z = safe_call(name, fn, mu, logvar)
    if not ok:
        return False
    if not isinstance(z, torch.Tensor) or tuple(z.shape) != (n, 3):
        return report(name, False, tr(f"输入 mu、logvar 的形状是 ({n}, 3)，z 应同形状；实际 {getattr(z, 'shape', z)!r}",
                                      f"mu and logvar have shape ({n}, 3), so z should have the same shape; "
                                      f"got {getattr(z, 'shape', z)!r}"))
    m, s = z.detach().mean(0), z.detach().std(0)
    if not torch.allclose(m, mu0, atol=0.06):
        return report(name, False, tr(f"z 的样本均值应≈mu {mu0.tolist()}，实际 {m.numpy().round(3).tolist()}",
                                      f"the sample mean of z should be ≈ mu {mu0.tolist()}, got {m.numpy().round(3).tolist()}"),
                      tr("z 应以 mu 为中心：在 mu 上加“标准差 × 标准正态噪声”，噪声的均值是 0",
                         "z should be centered on mu: add \"standard deviation × standard normal noise\" to mu; "
                         "the noise has mean 0"))
    if not torch.allclose(s, std0, rtol=0.05):
        hint = tr("logvar 是 log σ²，所以 σ = exp(0.5·logvar)", "logvar is log σ², so σ = exp(0.5·logvar)")
        if torch.allclose(s, std0 ** 2, rtol=0.05):
            hint = tr("你把 exp(logvar)（方差）当成了标准差：σ = exp(0.5·logvar)",
                      "you used exp(logvar) (the variance) as the standard deviation: σ = exp(0.5·logvar)")
        return report(name, False, tr(f"z 的样本标准差应≈{std0.tolist()}，实际 {s.numpy().round(3).tolist()}",
                                      f"the sample standard deviation of z should be ≈ {std0.tolist()}, "
                                      f"got {s.numpy().round(3).tolist()}"), hint)
    if not z.requires_grad:
        return report(name, False, tr("z 不能对 mu、logvar 求导", "z can't be differentiated with respect to mu and logvar"),
                      tr("Normal(...).sample() 这类采样不可导。重参数化的要点：随机性只来自一个与参数无关的噪声，"
                         "z 用普通的加法和乘法由 mu、σ 和这个噪声算出来",
                         "sampling like Normal(...).sample() isn't differentiable. The point of reparameterization: "
                         "the randomness comes only from noise that doesn't depend on the parameters, and z is computed "
                         "from mu, σ, and that noise with ordinary addition and multiplication"))
    z.sum().backward()
    if mu.grad is None or not torch.allclose(mu.grad, torch.ones_like(mu)):
        return report(name, False, tr("∂Σz/∂mu 应处处等于 1（z = mu + σ·eps 对 mu 的导数是 1）",
                                      "∂Σz/∂mu should equal 1 everywhere (the derivative of z = mu + σ·eps with respect to mu is 1)"))
    if logvar.grad is None or torch.count_nonzero(logvar.grad) == 0:
        return report(name, False, tr("z 对 logvar 没有梯度", "z has no gradient with respect to logvar"),
                      tr("σ 要由 logvar 用 torch 运算算出来，并参与 z 的计算（别 detach、别转成 numpy）",
                         "compute σ from logvar with torch operations and use it in computing z "
                         "(don't detach it or convert it to numpy)"))
    small_mu, small_lv = torch.zeros(4, 5), torch.zeros(4, 5)
    ok1, z1 = safe_call(name, fn, small_mu, small_lv)
    ok2, z2 = safe_call(name, fn, small_mu, small_lv)
    if not (ok1 and ok2):
        return False
    if torch.equal(z1, z2):
        return report(name, False, tr("两次调用得到完全相同的 z——每次都应重新抽一份噪声 eps",
                                      "two calls gave exactly the same z: each call should draw fresh noise eps"),
                      tr("噪声要在函数内部每次调用时重新抽，而不是在函数外面算好一次反复用",
                         "draw the noise inside the function on every call, rather than computing it once outside "
                         "the function and reusing it"))
    return report(name, True)


def _ref_vae_kl(mu, logvar):
    return -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum()


def vae_kl(fn):
    """fn(mu, logvar) -> KL(N(mu, σ²) ‖ N(0, I)), summed over the batch and all latent dimensions (the pytorch/examples convention)."""
    import torch

    name = tr("VAE 的 KL 项", "the VAE's KL term")
    torch.manual_seed(0)
    cases = [(torch.zeros(3, 4), torch.zeros(3, 4)),
             (torch.randn(8, 20), torch.randn(8, 20)),
             (torch.full((2, 5), 1.5), torch.full((2, 5), -2.0))]
    for mu, logvar in cases:
        ok, got = safe_call(name, fn, mu, logvar)
        if not ok:
            return False
        try:
            g = float(got)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个标量（0 维张量或数），实际形状 {getattr(got, 'shape', None)}",
                                          f"should return a scalar (a 0-d tensor or a number), got shape {getattr(got, 'shape', None)}"),
                          tr("对所有元素求和：(...).sum()", "sum over all elements: (...).sum()"))
        ref = float(_ref_vae_kl(mu, logvar))
        if not math.isclose(g, ref, rel_tol=1e-5, abs_tol=1e-5):
            hint = "−0.5 · Σ(1 + logvar − mu² − exp(logvar))"
            if ref != 0 and math.isclose(g, ref / mu.numel(), rel_tol=1e-5):
                hint = tr("你对所有元素取了平均；pytorch/examples 的口径是对 batch 和潜维度全部求和（与 BCE 的 reduction='sum' 一致）",
                          "you averaged over all elements; the pytorch/examples convention sums over the batch and all "
                          "latent dimensions (consistent with BCE's reduction='sum')")
            elif ref != 0 and mu.dim() == 2 and math.isclose(g, ref / mu.shape[0], rel_tol=1e-5):
                hint = tr("你对潜维度求和、再对 batch 取了平均——这也是一种常见口径（每张图的 KL），"
                          "但本课与 pytorch/examples 一致，对 batch 也求和（BCE 用的是 reduction='sum'，两项口径要相同）",
                          "you summed over latent dimensions and then averaged over the batch. That is also a common "
                          "convention (KL per image), but this course follows pytorch/examples and sums over the batch "
                          "too (BCE uses reduction='sum', and the two terms must use the same convention)")
            elif math.isclose(g, -ref, rel_tol=1e-5, abs_tol=1e-5):
                hint = tr("符号反了：KL ≥ 0，前面是 −0.5", "the sign is flipped: KL ≥ 0, and the factor in front is −0.5")
            return report(name, False, tr(f"mu 形状 {tuple(mu.shape)} 的一组输入：期望 {ref:.5f}，实际 {g:.5f}",
                                          f"for inputs with mu of shape {tuple(mu.shape)}: expected {ref:.5f}, got {g:.5f}"),
                          hint)
    mu = torch.randn(4, 3, requires_grad=True)
    logvar = torch.randn(4, 3, requires_grad=True)
    ok, out = safe_call(name, fn, mu, logvar)
    if not ok:
        return False
    if not getattr(out, "requires_grad", False):
        return report(name, False, tr("KL 项要能对 mu、logvar 求导（用 torch 运算，不要转成 numpy 或 .item()）",
                                      "the KL term must be differentiable with respect to mu and logvar "
                                      "(use torch operations; don't convert to numpy or call .item())"))
    return report(name, True)


def interpolate(fn):
    """fn(z1, z2, n) -> an (n, d) tensor: row 0 = z1, last row = z2, evenly spaced linear interpolation in between."""
    import torch

    name = tr("潜空间插值 interpolate", "interpolate (latent-space interpolation)")
    torch.manual_seed(0)
    z1, z2 = torch.randn(5), torch.randn(5)
    ok, out = safe_call(name, fn, z1, z2, 7)
    if not ok:
        return False
    if not isinstance(out, torch.Tensor) or tuple(out.shape) != (7, 5):
        return report(name, False, tr(f"z1、z2 形状 (5,)、n=7 时应返回 (7, 5) 的张量，实际 {getattr(out, 'shape', out)!r}",
                                      f"with z1, z2 of shape (5,) and n=7, it should return a (7, 5) tensor, "
                                      f"got {getattr(out, 'shape', out)!r}"),
                      tr("先造 n 个从 0 到 1 等距的插值系数，把它变成一列，再借助广播一次算出 n 行",
                         "first make n evenly spaced interpolation weights from 0 to 1, turn them into a column, "
                         "then use broadcasting to compute all n rows at once"))
    out = out.detach().float()
    if not torch.allclose(out[0], z1, atol=1e-6) or not torch.allclose(out[-1], z2, atol=1e-6):
        return report(name, False, tr("第一行应等于 z1、最后一行应等于 z2", "the first row should equal z1 and the last row z2"),
                      tr("t 从 0 走到 1，两端都要包含", "t goes from 0 to 1, with both ends included"))
    ref = torch.stack([(1 - t) * z1 + t * z2 for t in torch.linspace(0, 1, 7)])
    if not torch.allclose(out, ref, atol=1e-5):
        return report(name, False, tr("中间各行不是等距的线性插值", "the rows in between are not evenly spaced linear interpolation"),
                      tr("相邻两行之差应处处等于 (z2 − z1)/(n − 1)",
                         "the difference between neighboring rows should always equal (z2 − z1)/(n − 1)"))
    return report(name, True)


# ---------- ranges for training results ----------
def vae_test_loss(loss):
    """Test loss (BCE + KL, per image) of an MNIST VAE (pytorch/examples architecture, z=20) trained for 5 epochs on a 10,000-image training subset."""
    return _in_range(tr("MNIST VAE 测试损失（每张图）", "MNIST VAE test loss (per image)"), loss, 118, 150,
                     tr("本机实测 10k 子集 × 5 epochs ≈ 132–133（全量 60k × 10 epochs ≈ 105.5–106，与 NVIDIA Base Command Manager 10 手册里"
                        "一次 pytorch/examples 默认配置的运行日志 105.87 对齐；pytorch/examples 仓库本身没有公布这个数）。"
                        "偏高很多：检查 BCE 是否 reduction='sum' 并除以图片张数、输入是否在 [0, 1]、解码器最后是否 sigmoid；"
                        "只有几或几十：多半是对像素取了平均而不是求和",
                        "measured on the author's machine: 10k subset × 5 epochs ≈ 132–133 (full 60k × 10 epochs ≈ "
                        "105.5–106, in line with the 105.87 in a run log of the pytorch/examples default config in the "
                        "NVIDIA Base Command Manager 10 manual; the pytorch/examples repo itself doesn't publish this "
                        "number). Much higher: check that BCE uses reduction='sum' and is divided by the number of "
                        "images, that the inputs are in [0, 1], and that the decoder ends with a sigmoid. Only a few or "
                        "a few dozen: you most likely averaged over pixels instead of summing"))


def knn_latent_accuracy(acc):
    """Test-set classification accuracy of kNN (k=5) using the μ of a FashionMNIST VAE as features."""
    return _in_range(tr("潜空间 kNN 准确率（FashionMNIST）", "latent-space kNN accuracy (FashionMNIST)"), acc, 0.60, 0.88,
                     tr("本机实测 z=20、1 万张训练子集、3 epochs：β 越大越低，约 0.75–0.80（PCA-20 + kNN 约 0.81）。"
                        "接近 0.10 说明训练集的 μ 与标签对不上，或把测试集也拿去 fit 了；"
                        "用的应是编码器输出的 μ（不是采样出来的 z）",
                        "measured on the author's machine with z=20, a 10,000-image training subset, 3 epochs: the "
                        "larger β, the lower, about 0.75–0.80 (PCA-20 + kNN: about 0.81). Close to 0.10 means the "
                        "training set's μ doesn't line up with the labels, or you fit on the test set too; use the μ "
                        "output by the encoder (not a sampled z)"))


def linear_ae_vs_pca(ae_err, pca_err):
    """A linear autoencoder's reconstruction error should be close to, but not clearly below, PCA's with the same dimension (Baldi & Hornik 1989)."""
    name = tr("线性自编码器 vs PCA", "linear autoencoder vs PCA")
    try:
        a, p = float(ae_err), float(pca_err)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：线性 AE 的重建误差、PCA 的重建误差",
                                      "pass two numbers: the linear AE's reconstruction error and PCA's"))
    if not (np.isfinite(a) and np.isfinite(p)) or p <= 0:
        return report(name, False, tr(f"误差应是正的有限数，实际 AE {a}、PCA {p}",
                                      f"the errors should be positive finite numbers, got AE {a}, PCA {p}"))
    if a < 0.98 * p:
        return report(name, False, tr(f"线性 AE 的误差 {a:.5f} 明显低于 PCA {p:.5f}——这不应发生",
                                      f"the linear AE's error {a:.5f} is clearly below PCA's {p:.5f}: this shouldn't happen"),
                      tr("PCA 是同维线性重建的最优解（Eckart–Young）。检查两者是否用了同一份数据、同一个误差口径"
                         "（每像素平方误差的平均）、同一个潜维度，以及 AE 里是不是混进了非线性激活",
                         "PCA is the optimal linear reconstruction for a given dimension (Eckart–Young). Check that both "
                         "use the same data, the same error measure (mean squared error per pixel), and the same latent "
                         "dimension, and that no nonlinear activation slipped into the AE"))
    return report(name, a <= 1.3 * p,
                  tr(f"线性 AE 的误差 {a:.5f} 是 PCA {p:.5f} 的 {a / p:.2f} 倍，还没训到位（期望 ≤ 1.3 倍）",
                     f"the linear AE's error {a:.5f} is {a / p:.2f} times PCA's {p:.5f}; it isn't trained enough yet "
                     f"(expected ≤ 1.3 times)"),
                  tr("多训几个 epoch，或调大学习率；线性 AE 的误差面没有坏的局部极小，训够了会贴近 PCA",
                     "train a few more epochs or raise the learning rate; a linear AE's error surface has no bad local "
                     "minima, so with enough training it gets close to PCA"))


def beta_trend(results):
    """results[beta] = {"bce": [3 seeds], "kl": [...], "knn": [...]}, beta ∈ {0.1, 1, 4}.

    Checks the structure and the trend: the larger β, the smaller the mean KL per image and the larger the mean BCE per image."""
    name = tr("β 扫描的结果与趋势", "results and trend of the β sweep")
    if not isinstance(results, dict):
        return report(name, False, tr(f"results 应是 dict，实际是 {type(results).__name__}",
                                      f"results should be a dict, got {type(results).__name__}"))
    try:
        keys = sorted(float(k) for k in results)
    except (TypeError, ValueError):
        return report(name, False, tr(f"键应是 β 的数值，实际 {list(results)!r}",
                                      f"the keys should be the values of β, got {list(results)!r}"))
    if keys != sorted(float(b) for b in BETAS):
        return report(name, False, tr(f"应恰好包含 β ∈ {BETAS}，实际 {keys}",
                                      f"should contain exactly β ∈ {BETAS}, got {keys}"))
    means = {}
    for b in sorted(results, key=float):
        v = results[b]
        if not isinstance(v, dict) or not {"bce", "kl", "knn"} <= set(v):
            return report(name, False, tr(f"results[{b}] 应是含 bce / kl / knn 三个列表的 dict",
                                          f"results[{b}] should be a dict with three lists: bce / kl / knn"))
        for key in ("bce", "kl", "knn"):
            vals = list(v[key])
            if len(vals) != N_SEEDS:
                return report(name, False, tr(f"results[{b}]['{key}'] 应有 {N_SEEDS} 个种子的结果，实际 {len(vals)} 个",
                                              f"results[{b}]['{key}'] should have results for {N_SEEDS} seeds, got {len(vals)}"))
            if not all(np.isfinite(float(x)) for x in vals):
                return report(name, False, tr(f"results[{b}]['{key}'] 里有非有限数：{vals}",
                                              f"results[{b}]['{key}'] contains non-finite values: {vals}"))
        if not all(0.0 <= float(x) <= 1.0 for x in v["knn"]):
            return report(name, False, tr(f"results[{b}]['knn'] 应是 [0, 1] 内的准确率：{list(v['knn'])}",
                                          f"results[{b}]['knn'] should be accuracies in [0, 1]: {list(v['knn'])}"))
        means[float(b)] = {k: float(np.mean([float(x) for x in v[k]])) for k in ("bce", "kl")}
    order = sorted(means)
    kl = [means[b]["kl"] for b in order]
    bce = [means[b]["bce"] for b in order]
    if not all(x > y for x, y in zip(kl, kl[1:])):
        return report(name, False, tr(f"KL/张的均值应随 β 增大而单调减小，实际 {np.round(kl, 2).tolist()}",
                                      f"the mean KL per image should decrease monotonically as β grows, got {np.round(kl, 2).tolist()}"),
                      tr("β 加大了 KL 惩罚；若趋势反了，检查训练损失是不是写成了 BCE + KL/β，或评估时的 KL 是否除以了张数",
                         "β scales up the KL penalty; if the trend is reversed, check whether the training loss was "
                         "written as BCE + KL/β, and whether the evaluation KL was divided by the number of images"))
    return report(name, all(x < y for x, y in zip(bce, bce[1:])),
                  tr(f"BCE/张的均值应随 β 增大而单调增大，实际 {np.round(bce, 2).tolist()}",
                     f"the mean BCE per image should increase monotonically as β grows, got {np.round(bce, 2).tolist()}"),
                  tr("重建误差与 KL 此消彼长；若不单调，检查三个 β 是否用了相同的数据、epochs 与种子",
                     "reconstruction error and KL trade off against each other; if it isn't monotonic, check that the "
                     "three β values used the same data, epochs, and seeds"))


# ---------- end of S3: likelihood as an evaluation metric (binarization, bits/dim, importance weighting, MADE) ----------
LN2 = math.log(2)


def binarize(fn):
    """fn(X, seed) -> a 0/1 tensor with the same shape as X: treat each gray level as "the probability that the pixel
    is 1" and draw once (stochastic binarization, Salakhutdinov & Murray 2008); the same seed gives the same result,
    a different seed a different one.

    Checks: only 0/1; pixels with gray level 0 / 1 stay unchanged; each pixel's frequency of being 1 ≈ its gray level
    (4000 rows, largest deviation ≤ 0.05); reproducible.
    Specifically detects threshold binarization (gray level > 0.5 becomes 1) and not passing the seed to the generator."""
    import torch

    name = tr("随机二值化 binarize", "binarize (stochastic binarization)")
    # the seed for the test data must not be 0 or 1, which fn will use: otherwise the uniform numbers drawn by
    # torch.bernoulli would equal the probabilities themselves and the result would be all 0
    X = torch.rand(4000, 50, generator=torch.Generator().manual_seed(2026))
    X[:, :5] = 0.0
    X[:, 5:10] = 1.0
    ok, B = safe_call(name, fn, X.clone(), 0)
    if not ok:
        return False
    if not isinstance(B, torch.Tensor) or tuple(B.shape) != tuple(X.shape):
        return report(name, False, tr(f"应返回与输入同形状 {tuple(X.shape)} 的张量，实际 {getattr(B, 'shape', type(B).__name__)!r}",
                                      f"should return a tensor with the same shape as the input, {tuple(X.shape)}; "
                                      f"got {getattr(B, 'shape', type(B).__name__)!r}"))
    B = B.detach().float().cpu()
    if not torch.all((B == 0) | (B == 1)):
        return report(name, False, tr("结果里有 0 和 1 以外的值", "the result contains values other than 0 and 1"),
                      tr("二值化后每个像素只能是 0 或 1：按灰度当概率抽样",
                         "after binarization each pixel can only be 0 or 1: sample using the gray level as the probability"))
    if torch.equal(B, (X > 0.5).float()):
        return report(name, False, tr("结果和“灰度 > 0.5 记为 1”完全一样——这是阈值二值化，不是随机二值化",
                                      "the result is exactly \"gray level > 0.5 becomes 1\": that is threshold "
                                      "binarization, not stochastic binarization"),
                      tr("把灰度当作概率抽样（torch.bernoulli）。两种二值化下的似然相差约 20 nats；"
                         "MADE、IWAE 等论文用的是 Salakhutdinov & Murray 2008 的随机二值化",
                         "sample using the gray level as the probability (torch.bernoulli). The likelihoods under the "
                         "two binarizations differ by about 20 nats; papers such as MADE and IWAE use the stochastic "
                         "binarization of Salakhutdinov & Murray 2008"))
    if B[:, :5].sum() != 0 or B[:, 5:10].min() != 1:
        return report(name, False, tr("灰度为 0 的像素应永远是 0、灰度为 1 的应永远是 1",
                                      "pixels with gray level 0 should always be 0, and those with gray level 1 always 1"),
                      tr("按灰度当概率抽样：概率 0 抽不到 1",
                         "sample using the gray level as the probability: with probability 0 you can never draw a 1"))
    gap = float((B[:, 10:].mean(0) - X[:, 10:].mean(0)).abs().max())
    if gap > 0.05:
        return report(name, False, tr(f"每个像素为 1 的频率应≈它的灰度（4000 次里最大偏差 {gap:.3f}）",
                                      f"each pixel's frequency of being 1 should be ≈ its gray level "
                                      f"(largest deviation over 4000 draws: {gap:.3f})"),
                      tr("每个像素独立地以“它的灰度”为概率取 1",
                         "each pixel is independently 1 with probability equal to its gray level"))
    ok2, B2 = safe_call(name, fn, X.clone(), 0)
    ok3, B3 = safe_call(name, fn, X.clone(), 1)
    if not (ok2 and ok3):
        return False
    if not torch.equal(B, B2.detach().float().cpu()):
        return report(name, False, tr("同一个种子两次调用结果不同——二值化要只抽一次、可复现",
                                      "two calls with the same seed gave different results: binarization should be "
                                      "drawn once and be reproducible"),
                      tr("用 torch.Generator().manual_seed(seed) 建一个生成器，传给 torch.bernoulli 的 generator 参数",
                         "create a generator with torch.Generator().manual_seed(seed) and pass it to torch.bernoulli's "
                         "generator argument"))
    if torch.equal(B, B3.detach().float().cpu()):
        return report(name, False, tr("换了种子结果却完全相同", "a different seed gave exactly the same result"),
                      tr("种子要真正传进生成器", "make sure the seed actually goes into the generator"))
    return report(name, True)


def bits_per_dim(fn):
    """fn(nll_nats, n_dims=784) -> nll_nats / (n_dims · ln 2): converts the negative log-likelihood per image (nats) into bits per dimension."""
    name = tr("nats → bits/dim 换算 bits_per_dim", "bits_per_dim (nats → bits/dim conversion)")
    for nll, d in ((88.40, 784), (100.0, 784), (3.0, 1)):
        ok, got = safe_call(name, fn, nll, d)
        if not ok:
            return False
        try:
            g = float(got)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个数，实际 {type(got).__name__}",
                                          f"should return a number, got {type(got).__name__}"))
        want = nll / (d * LN2)
        if math.isclose(g, want, rel_tol=1e-6):
            continue
        hint = tr("bits/dim = nats ÷ (维数 × ln 2)：先换底（1 nat = 1/ln 2 ≈ 1.443 bit），再除以维数",
                  "bits/dim = nats ÷ (number of dimensions × ln 2): first change the base (1 nat = 1/ln 2 ≈ 1.443 bit), "
                  "then divide by the number of dimensions")
        if math.isclose(g, nll / d, rel_tol=1e-6):
            hint = tr("你只除了维数，还停留在 nats/dim：还要再除以 ln 2（自然对数 → 以 2 为底）",
                      "you only divided by the number of dimensions, so you're still in nats/dim: also divide by ln 2 "
                      "(natural log → base 2)")
        elif math.isclose(g, nll * LN2 / d, rel_tol=1e-6):
            hint = tr("ln 2 用反了：nats → bits 是除以 ln 2（1 nat ≈ 1.443 bit，比特数比 nats 大）",
                      "ln 2 is upside down: nats → bits means dividing by ln 2 (1 nat ≈ 1.443 bit, so the number of "
                      "bits is larger than the number of nats)")
        elif math.isclose(g, nll / LN2, rel_tol=1e-6):
            hint = tr("忘了除以维数（MNIST 每张图 784 个像素）",
                      "you forgot to divide by the number of dimensions (784 pixels per MNIST image)")
        elif math.isclose(g, nll / (d * math.log(10)), rel_tol=1e-6):
            hint = tr("用了 ln 10；bit 对应以 2 为底的对数，应除以 ln 2",
                      "you used ln 10; bits correspond to base-2 logarithms, so divide by ln 2")
        return report(name, False, tr(f"nll = {nll} nats、维数 {d}：结果不对",
                                      f"nll = {nll} nats, {d} dimensions: wrong result"), hint)
    return report(name, True)


def vae_binarized_neg_elbo(value, X_eval):
    """−ELBO (nats per image) on the test set of binarized MNIST (full 60,000 training images, 10 epochs,
    pytorch/examples architecture). X_eval is the evaluation data and **must be all 0/1**; otherwise the 105.5–105.9 on
    grayscale images (lecture S2) would also fall in the range. Range [99, 106]: 102.5–102.7 over 3 seeds on the
    author's CPU."""
    import torch

    name = tr("二值化 MNIST 上 VAE 的 −ELBO", "the VAE's −ELBO on binarized MNIST")
    try:
        X = torch.as_tensor(X_eval).detach()
    except (TypeError, ValueError, RuntimeError):
        return report(name, False, tr("第二个参数应传入评估用的数据张量（B_test）",
                                      "the second argument should be the evaluation data tensor (B_test)"))
    if not torch.all((X == 0) | (X == 1)):
        return report(name, False, tr("评估数据里有 0 和 1 以外的值——还在灰度图上评估",
                                      "the evaluation data contains values other than 0 and 1: you're still evaluating "
                                      "on grayscale images"),
                      tr("灰度图上的 BCE 不是似然；用 binarize(X_test, seed=1) 得到的 B_test 训练与评估",
                         "BCE on grayscale images isn't a likelihood; train and evaluate with the B_test from "
                         "binarize(X_test, seed=1)"))
    return _in_range(name, value, 99, 106,
                     tr("本机 CPU 3 个种子 102.5–102.7。约 85–90：多半用了阈值二值化（> 0.5）而不是随机二值化；"
                        "约 130：只用了 1 万张训练 5 个 epoch（要用全量 B_all、10 epochs）",
                        "102.5–102.7 over 3 seeds on the author's CPU. About 85–90: you most likely used threshold "
                        "binarization (> 0.5) instead of stochastic binarization. About 130: you trained on only "
                        "10,000 images for 5 epochs (use the full B_all and 10 epochs)"))


def log_mean_exp(fn):
    """fn(log_w) -> log((1/K)·Σ_k exp(log_w[k])) for each column: log_w has shape (K, number of images), and the result
    has shape (number of images,). This is the last step of the importance-weighted estimate (Burda et al. 2016):
    average the weights first, then take the log, computing everything in log space (logsumexp − log K).

    Checked exactly on constructed arrays (independent of training randomness): [[0, 0], [log 3, log 3]] →
    [log 2, log 2]; an asymmetric example with K = 3; log weights around −800 must not underflow; with K = 1 the input
    comes back unchanged. Specifically detects "forgot to subtract log K", "wrong dimension", "averaged log w (that's
    the ELBO)", "exp first, then sum (underflow)", and "hard-coded K"."""
    import torch

    name = tr("对数权重的平均 log_mean_exp", "log_mean_exp (averaging log weights)")
    cases = [torch.tensor([[0.0, 0.0], [math.log(3), math.log(3)]]),
             torch.tensor([[0.0, 1.0], [math.log(2), 2.0], [math.log(3), 3.0]]),
             torch.tensor([[-800.0, -1000.0, -5.0], [-801.0, -1002.0, -5.0], [-799.5, -1001.0, -5.0], [-800.2, -999.0, -5.0]]),
             torch.tensor([[1.5, -2.0, 0.25]])]

    # near −800, float32 values are about 6e-5 apart, so the tolerance is 1e-3; the errors we detect are all off by 0.1 or more
    def ref(lw):
        return torch.logsumexp(lw, dim=0) - math.log(lw.shape[0])

    for lw in cases:
        K, n = lw.shape
        before = lw.clone()
        ok, got = safe_call(name, fn, lw.clone())
        if not ok:
            return False
        try:
            g = torch.as_tensor(got).detach().double().cpu()
        except (TypeError, ValueError, RuntimeError):
            return report(name, False, tr(f"应返回一个张量，实际是 {type(got).__name__}",
                                          f"should return a tensor, got {type(got).__name__}"))
        want = ref(lw.double())
        if tuple(g.shape) != (n,):
            hint = tr("对第 0 维（K 个样本）求：torch.logsumexp(log_w, dim=0)，结果每张图一个数",
                      "reduce over dimension 0 (the K samples): torch.logsumexp(log_w, dim=0), giving one number per image")
            if tuple(g.shape) == (K,):
                hint = tr("沿错了维度：第 0 维是 K 个样本、第 1 维是图片——要对第 0 维做 logsumexp（dim=0）",
                          "wrong dimension: dimension 0 is the K samples and dimension 1 the images; do the logsumexp "
                          "over dimension 0 (dim=0)")
            return report(name, False, tr(f"log_w 的形状 ({K}, {n}) 时应返回形状 ({n},)，实际 {tuple(g.shape)}",
                                          f"for log_w of shape ({K}, {n}) it should return shape ({n},), got {tuple(g.shape)}"),
                          hint)
        if torch.allclose(g, want, atol=1e-3, rtol=0):
            continue
        hint = tr("log((1/K)·Σ_k w_k) = torch.logsumexp(log_w, dim=0) − log K，K = log_w.shape[0]",
                  "log((1/K)·Σ_k w_k) = torch.logsumexp(log_w, dim=0) − log K, with K = log_w.shape[0]")
        if not torch.all(torch.isfinite(g)):
            hint = tr("结果里有 −inf / NaN：对数权重是几百个 nats 的负数，先 exp 再求和会下溢成 0、取对数得 −∞。"
                      "全程在对数上算：torch.logsumexp(log_w, dim=0) − log K",
                      "the result contains −inf / NaN: the log weights are negative numbers of several hundred nats, "
                      "so exponentiating first and then summing underflows to 0, and its log is −∞. Compute everything "
                      "in log space: torch.logsumexp(log_w, dim=0) − log K")
        elif K > 1 and torch.allclose(g, want + math.log(K), atol=1e-3, rtol=0):
            hint = tr("忘了减 log K：logsumexp 算的是 log Σ_k w_k，平均还要再除以 K，即减去 log K（K = log_w.shape[0]）",
                      "you forgot to subtract log K: logsumexp computes log Σ_k w_k, and the average also needs a "
                      "division by K, i.e. subtracting log K (K = log_w.shape[0])")
        elif K > 1 and torch.allclose(g, lw.double().mean(0), atol=1e-3, rtol=0):
            hint = tr("你对 log w 取了平均——那是先取对数、再平均，也就是 ELBO；这里要先平均权重、再取对数：logsumexp − log K",
                      "you averaged log w: that takes the log first and then averages, which is the ELBO; here you "
                      "need to average the weights first and then take the log: logsumexp − log K")
        elif K > 1 and n > 1 and K == n and torch.allclose(g, torch.logsumexp(lw.double(), dim=1) - math.log(n), atol=1e-3, rtol=0):
            hint = tr("沿错了维度：第 0 维是 K 个样本、第 1 维是图片——要对第 0 维做 logsumexp（dim=0）",
                      "wrong dimension: dimension 0 is the K samples and dimension 1 the images; do the logsumexp "
                      "over dimension 0 (dim=0)")
        elif K > 1 and any(torch.allclose(g, want + math.log(K) - math.log(c), atol=1e-3, rtol=0) for c in (10, 100, 1000)):
            hint = tr("减的是 log K，K 要从 log_w 的形状来（log_w.shape[0]），不要写死成某个数",
                      "you subtract log K, and K has to come from the shape of log_w (log_w.shape[0]); don't hard-code it")
        elif torch.allclose(g, -want, atol=1e-3, rtol=0):
            hint = tr("符号反了：这里返回 log p(x) 的估计（对数权重的平均），负号留给调用它的 iw_nll",
                      "the sign is flipped: this returns the estimate of log p(x) (the average of the log weights); "
                      "leave the minus sign to iw_nll, which calls it")
        elif torch.allclose(g, lw.double().max(0).values - math.log(K), atol=1e-3, rtol=0):
            hint = tr("只取了最大的一项：logsumexp 要把所有 K 项都加进来（torch.logsumexp 会处理数值稳定）",
                      "you kept only the largest term: logsumexp has to include all K terms (torch.logsumexp takes "
                      "care of numerical stability)")
        if not torch.equal(lw, before):
            hint = tr("函数改动了传进来的 log_w；", "the function modified the log_w passed in; ") + hint
        return report(name, False, tr(f"log_w = {lw.tolist()}：期望 {[round(float(x), 4) for x in want]}，"
                                      f"实际 {[round(float(x), 4) for x in g]}",
                                      f"log_w = {lw.tolist()}: expected {[round(float(x), 4) for x in want]}, "
                                      f"got {[round(float(x), 4) for x in g]}"), hint)
    return report(name, True)


def iw_estimates(iw, neg_elbo):
    """iw = {1: …, 10: …, 100: …}: importance-weighted estimates of −log p(x) (nats per image) for one VAE; neg_elbo: its −ELBO.

    Checks (Burda et al. 2016, theorem 1): K = 1 ≈ −ELBO (within 1; each draws z once); the larger K, the smaller the
    estimate (tolerance 0.2); K = 100 is 3–7 nats below −ELBO, and K = 10 and K = 100 differ by ≤ 2.5 (on the author's
    machine the gap is 4.76–4.8 on CPU and 4.77 on MPS, and K = 10→100 drops by 1.33; forgetting to subtract log K
    after logsumexp gives a gap of about 9.4 and a K = 10→100 drop of about 3.6, which the old upper bound of 10 didn't
    catch)."""
    name = tr("重要性加权估计（K = 1、10、100）", "importance-weighted estimates (K = 1, 10, 100)")
    try:
        v = {int(k): float(x) for k, x in iw.items()}
        e = float(neg_elbo)
    except (TypeError, ValueError, AttributeError):
        return report(name, False, tr("iw 应是 {K: 估计值} 的 dict，neg_elbo 应是一个数",
                                      "iw should be a dict {K: estimate}, and neg_elbo a number"))
    if sorted(v) != [1, 10, 100]:
        return report(name, False, tr(f"应恰好包含 K = 1、10、100，实际 {sorted(v)}",
                                      f"should contain exactly K = 1, 10, 100, got {sorted(v)}"))
    if not all(math.isfinite(x) for x in [*v.values(), e]):
        return report(name, False, tr(f"估计值里有 NaN / inf：{v}", f"the estimates contain NaN / inf: {v}"),
                      tr("对数权重要先 logsumexp 再减 log K，不要先 exp 再求和（会下溢）",
                         "apply logsumexp to the log weights and then subtract log K; don't exponentiate first and "
                         "then sum (it underflows)"))
    if abs(v[1] - e) > 1.0:
        return report(name, False, tr(f"K = 1 的估计（{v[1]:.2f}）应≈ −ELBO（{e:.2f}）",
                                      f"the K = 1 estimate ({v[1]:.2f}) should be ≈ −ELBO ({e:.2f})"),
                      tr("K = 1 时“先平均权重再取对数”就是单个对数权重 = ELBO 的一次采样；"
                         "检查 log p(z) 与 log q(z|x) 的常数项与符号，以及返回的是负对数似然（正数）",
                         "with K = 1, \"average the weights, then take the log\" is just a single log weight, i.e. one "
                         "sample of the ELBO; check the constant terms and signs of log p(z) and log q(z|x), and that "
                         "you return the negative log-likelihood (a positive number)"))
    if not (v[1] + 0.2 >= v[10] and v[10] + 0.2 >= v[100]):
        return report(name, False, tr(f"估计应随 K 增大而减小（界变紧），实际 K=1/10/100：{v[1]:.2f} / {v[10]:.2f} / {v[100]:.2f}",
                                      f"the estimate should decrease as K grows (the bound tightens), got K=1/10/100: "
                                      f"{v[1]:.2f} / {v[10]:.2f} / {v[100]:.2f}"),
                      tr("先在 K 个对数权重上做 logsumexp，再减 log K（先用 ck.log_mean_exp 单独检查这一步）",
                         "apply logsumexp over the K log weights, then subtract log K (check this step on its own "
                         "first with ck.log_mean_exp)"))
    gap = e - v[100]
    if gap > 7.0 or v[10] - v[100] > 2.5:
        return report(name, False, tr(f"变紧得太多：K = 100 比 −ELBO 小 {gap:.2f} nats、K = 10→100 降了 {v[10] - v[100]:.2f}"
                                      "（本机约 4.8 与 1.3）",
                                      f"the bound tightens too much: K = 100 is {gap:.2f} nats below −ELBO, and "
                                      f"K = 10→100 drops by {v[10] - v[100]:.2f} (about 4.8 and 1.3 on the author's machine)"),
                      tr("logsumexp 之后要减 log K（K = 100 时差 log 100 ≈ 4.6 nats）——先用 ck.log_mean_exp 单独检查；"
                         "也检查 log q(z|x) 里用的是 logvar（= log σ²）",
                         "subtract log K after logsumexp (with K = 100 that's log 100 ≈ 4.6 nats); check it on its own "
                         "first with ck.log_mean_exp. Also check that log q(z|x) uses logvar (= log σ²)"))
    if gap < 3.0:
        return report(name, False, tr(f"K = 100 应比 −ELBO 小 3–7 nats（本机约 4.8），实际只小 {gap:.2f}",
                                      f"K = 100 should be 3–7 nats below −ELBO (about 4.8 on the author's machine), "
                                      f"but it is only {gap:.2f} below"),
                      tr("几乎没有变紧：你可能对对数权重直接取了平均（那还是 ELBO），应先平均权重、再取对数",
                         "the bound barely tightened: you may have averaged the log weights directly (that is still "
                         "the ELBO); average the weights first, then take the log"))
    return report(name, True)


def made_masks(fn):
    """fn(n_in, n_hidden, rng) -> (mask_in (H, D), mask_out (D, H), mask_direct (D, D)): Germain et al. 2015,
    eqs. (8)(9)(11), natural ordering (inputs numbered 1…D), with m(k) ∈ {1, …, D−1} drawn from rng.

    Checked on a small example with D = 12, H = 40: shapes, only 0/1, the autoregressive property (M_V·M_W and the
    direct mask are all 0 where d′ ≥ d), the range of m(k), entry-by-entry agreement with eqs. (8)(9), the direct
    connections being strictly lower triangular, different masks for a different rng, and identical masks for an rng
    with the same seed (reproducibility)."""
    import torch

    name = tr("MADE 的掩码 made_masks", "made_masks (MADE masks)")
    D, H = 12, 40
    ok, out = safe_call(name, fn, D, H, np.random.default_rng(0))
    if not ok:
        return False
    try:
        mi, mo, md = [torch.as_tensor(m).detach().float().cpu() for m in out]
    except (TypeError, ValueError):
        return report(name, False, tr("应返回三个掩码 (mask_in, mask_out, mask_direct)",
                                      "should return three masks (mask_in, mask_out, mask_direct)"))
    if tuple(mi.shape) != (H, D) or tuple(mo.shape) != (D, H) or tuple(md.shape) != (D, D):
        return report(name, False, tr(f"形状应为 ({H}, {D})、({D}, {H})、({D}, {D})，实际 {tuple(mi.shape)}、{tuple(mo.shape)}、{tuple(md.shape)}",
                                      f"the shapes should be ({H}, {D}), ({D}, {H}), ({D}, {D}); got "
                                      f"{tuple(mi.shape)}, {tuple(mo.shape)}, {tuple(md.shape)}"),
                      tr("nn.Linear 的权重形状是 (输出, 输入)，掩码要与权重同形状",
                         "an nn.Linear weight has shape (outputs, inputs), and each mask must have the same shape as its weight"))
    if not all(torch.all((m == 0) | (m == 1)) for m in (mi, mo, md)):
        return report(name, False, tr("掩码只能含 0 和 1", "the masks may contain only 0 and 1"))
    paths = mo @ mi                                        # (D, D): number of paths from input d′ to output d through the hidden layer
    upper = torch.triu(torch.ones(D, D))                   # positions with d′ ≥ d (diagonal included)
    leak = (paths + md) * upper
    if leak.sum() > 0:
        i, j = map(int, torch.nonzero(leak)[0])
        return report(name, False, tr(f"输出 {i + 1} 能看到输入 {j + 1}（编号从 1 起）：违反了自回归性质"
                                      "（输出 d 只能依赖 x_1 … x_{d−1}）",
                                      f"output {i + 1} can see input {j + 1} (numbered from 1): this violates the "
                                      "autoregressive property (output d may depend only on x_1 … x_{d−1})"),
                      tr("输入→隐藏用 m(k) ≥ d（大于等于），隐藏→输出用 d > m(k)（严格大于），直连用严格下三角",
                         "input→hidden uses m(k) ≥ d (greater than or equal), hidden→output uses d > m(k) (strictly "
                         "greater), and the direct connections are strictly lower triangular"))
    m = mi.sum(1)                                          # with natural ordering, the number of inputs unit k connects to is m(k)
    if m.min() < 1 or m.max() > D - 1:
        return report(name, False, tr(f"每个隐藏单元的 m(k) 应在 1 … D−1 之间，实际 {int(m.min())} … {int(m.max())}",
                                      f"each hidden unit's m(k) should be between 1 and D−1, got {int(m.min())} … {int(m.max())}"),
                      tr("m(k) = 0 的单元什么也看不到；m(k) = D 的单元看到了全部输入、哪个输出都不能用。"
                         "注意 rng.integers(low, high) 不含 high",
                         "a unit with m(k) = 0 sees nothing; a unit with m(k) = D sees every input, so no output can use "
                         "it. Note that rng.integers(low, high) excludes high"))
    d = torch.arange(1, D + 1, dtype=torch.float32)
    if not torch.equal(mi, (d[None, :] <= m[:, None]).float()):
        return report(name, False, tr("输入→隐藏的掩码不是式 (8) 的形状：单元 k 应连接 x_1 … x_{m(k)}（前 m(k) 个输入全为 1）",
                                      "the input→hidden mask doesn't have the form of eq. (8): unit k should connect to "
                                      "x_1 … x_{m(k)} (the first m(k) inputs are all 1)"),
                      tr("M^W[k, d] = 1[m(k) ≥ d]——是“大于等于”，不是“等于”",
                         "M^W[k, d] = 1[m(k) ≥ d]: \"greater than or equal\", not \"equal\""))
    if not torch.equal(mo, (d[:, None] > m[None, :]).float()):
        return report(name, False, tr("隐藏→输出的掩码不是式 (9) 的形状：输出 d 应连接所有 m(k) < d 的隐藏单元",
                                      "the hidden→output mask doesn't have the form of eq. (9): output d should connect "
                                      "to every hidden unit with m(k) < d"),
                      tr("M^V[d, k] = 1[d > m(k)]；只要不违反自回归性质，能连的都要连上",
                         "M^V[d, k] = 1[d > m(k)]; connect everything you can, as long as it doesn't violate the "
                         "autoregressive property"))
    if not torch.equal(md, torch.tril(torch.ones(D, D), -1)):
        return report(name, False, tr("直连掩码应是严格下三角（对角线及以上为 0、以下全为 1）：输出 d 直接看到所有 x_{<d}",
                                      "the direct mask should be strictly lower triangular (0 on and above the diagonal, "
                                      "1 everywhere below): output d sees all of x_{<d} directly"),
                      tr("式 (11)：直连同样要满足自回归性质，但不经过隐藏层，所以 d′ < d 的位置全连",
                         "eq. (11): the direct connections must satisfy the autoregressive property too, but they skip "
                         "the hidden layer, so every position with d′ < d is connected"))
    ok2, out2 = safe_call(name, fn, D, H, np.random.default_rng(1))
    if not ok2:
        return False
    if len(torch.unique(m)) < 2 or torch.equal(torch.as_tensor(out2[0]).detach().float().cpu(), mi):
        return report(name, False, tr("换了 rng，掩码却完全相同（或所有单元的 m(k) 都一样）",
                                      "a different rng gave exactly the same masks (or every unit has the same m(k))"),
                      tr("m(k) 要用传进来的 rng 随机抽", "draw m(k) at random with the rng passed in"))
    ok3, out3 = safe_call(name, fn, D, H, np.random.default_rng(0))
    if not ok3:
        return False
    if not torch.equal(torch.as_tensor(out3[0]).detach().float().cpu(), mi):
        return report(name, False, tr("同一个种子的 rng 两次调用，得到的掩码不同——MADE(seed=0) 每次运行都会不一样，结果不可复现",
                                      "two calls with rngs of the same seed gave different masks: MADE(seed=0) would "
                                      "differ on every run, so results wouldn't be reproducible"),
                      tr("m(k) 要用传进来的 rng 抽（rng.integers(...)），不要在函数里新建 np.random.default_rng() 或用全局的 np.random",
                         "draw m(k) with the rng passed in (rng.integers(...)); don't create a new "
                         "np.random.default_rng() inside the function or use the global np.random"))
    return report(name, True)


def made_autoregressive(model, n_in=784):
    """Checks the whole network with its Jacobian: the derivatives of output d with respect to inputs x_d, x_{d+1}, …
    must all be 0 (the model may be on any device; the check copies it to the CPU). A model that "peeks" at the answer
    gets an unrealistically good likelihood."""
    import copy

    import torch

    name = tr("MADE 的自回归性质（雅可比检查）", "MADE's autoregressive property (Jacobian check)")
    try:
        cpu_model = copy.deepcopy(model).cpu().eval()
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"无法复制模型 {type(e).__name__}: {e}", f"couldn't copy the model: {type(e).__name__}: {e}"),
                      tr("传入 MADE 模型本身（nn.Module）", "pass the MADE model itself (an nn.Module)"))
    x = torch.rand(1, n_in, generator=torch.Generator().manual_seed(0))    # leaves the global random state alone
    try:
        J = torch.autograd.functional.jacobian(lambda z: cpu_model(z)[0], x)[:, 0, :]
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"前向计算出错 {type(e).__name__}: {e}", f"error in the forward pass: {type(e).__name__}: {e}"))
    if tuple(J.shape) != (n_in, n_in):
        return report(name, False, tr(f"模型输出应有 {n_in} 个 logit（每个像素一个），雅可比形状实际 {tuple(J.shape)}",
                                      f"the model output should have {n_in} logits (one per pixel); the Jacobian's "
                                      f"shape is {tuple(J.shape)}"))
    upper = torch.triu(torch.ones(n_in, n_in))
    bad = J.abs() * upper > 0
    if bad.any():
        i, j = map(int, torch.nonzero(bad)[0])
        return report(name, False, tr(f"输出 {i + 1} 依赖输入 {j + 1}（编号从 1 起）：模型“偷看”了答案，似然会低得不真实",
                                      f"output {i + 1} depends on input {j + 1} (numbered from 1): the model \"peeks\" at "
                                      f"the answer, so its negative log-likelihood will be unrealistically low"),
                      tr("每个 MaskedLinear 都要用 weight * mask；直连那一层也要掩码",
                         "every MaskedLinear must use weight * mask; the direct-connection layer needs a mask too"))
    if float(J.abs().sum()) == 0:
        return report(name, False, tr("输出对任何输入都没有导数", "the outputs have zero derivative with respect to every input"),
                      tr("检查掩码是不是全为 0", "check whether the masks are all 0"))
    return report(name, True)


def made_test_nll(value):
    """−log p(x) (nats per image) of MADE (784-500-784 + direct connections, natural ordering, Adam 1e-3, batch 100,
    10 epochs) on the binarized MNIST test set. Range [88, 97]: 92.2–92.5 over 3 seeds on the author's CPU."""
    return _in_range(tr("MADE 测试集负对数似然", "MADE test-set negative log-likelihood"), value, 88, 97,
                     tr("本机 CPU 3 个种子 92.2–92.5（30 epochs 最好约 91.3）。约 100–105：多半漏了输入→输出的直连"
                        "（本机无直连 10 epochs 103.7）；约 72：用了阈值二值化；远低于 85：检查自回归性质"
                        "（ck.made_autoregressive）——“偷看”答案的模型似然会好得不真实；"
                        "约 206：模型没训练起来（这是独立像素基线的水平）",
                        "92.2–92.5 over 3 seeds on the author's CPU (best about 91.3 at 30 epochs). About 100–105: you "
                        "most likely left out the direct input→output connections (103.7 without them at 10 epochs on "
                        "the author's machine). About 72: you used threshold binarization. Far below 85: check the "
                        "autoregressive property (ck.made_autoregressive); a model that peeks at the answer gets an "
                        "unrealistically good likelihood. About 206: the model didn't train (that's the level of the "
                        "independent-pixel baseline)"))
