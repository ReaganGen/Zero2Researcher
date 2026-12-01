"""Week 17 self-checks. Usage: from zero2researcher.checks import week17 as ck; ck.alpha_bar(alpha_bar)

Function exercises pass the function itself (no parentheses), e.g. ck.cfg_combine(cfg_combine); the
other checks take the result you computed.

This week's conventions:
- DDPM (Ho, Jain & Abbeel 2020, arXiv:2006.11239): x = √ᾱ·x_data + √(1−ᾱ)·ε, **time 0 is data**.
  The paper's discrete schedule raises β linearly from 1e-4 to 0.02 with T = 1000; the course code
  uses its continuous limit ᾱ(τ) = exp(−(0.1·τ + 9.95·τ²)), τ ∈ [0, 1] (τ = i/T), which differs from
  the discrete ∏(1 − β_i) by < 1e-3 everywhere.
- Flow Matching (week 16): x_t = t·x_data + (1−t)·ε, **t = 0 is noise**. The two conventions run
  time in opposite directions.
- score (E3c): write the data coefficient as a and the noise coefficient as σ (FM: a = t, σ = 1 − t;
  DDPM: a = √ᾱ, σ = √(1−ᾱ)); score = −ε/σ, and Tweedie: data = (x_t + σ²·score)/a. The checks'
  ground truth comes from closed forms for Gaussian data and doesn't depend on any network.
- Classifier-free guidance uses the convention of the original Ho & Salimans 2022 paper (arXiv:2207.12598):
  guided = (1 + w)·cond − w·uncond, **w = 0 is the plain conditional model (no guidance)**.
  The MIT 6.S184 lecture notes use (1 − w)·uncond + w·cond; the two are related by w_MIT = 1 + w_Ho.
Training results are checked against plausible ranges, based on measurements on our machine ± a margin.
torch is imported only inside functions.
"""
import math

import numpy as np

from .. import tr
from . import report, safe_call

STEPS = (2, 5, 20, 100)
METHODS = ("FM", "DDPM")
WS = (0, 1, 3)
N_SEEDS = 3


def _ref_alpha_bar(tau):
    return (-(0.1 * tau + 9.95 * tau ** 2)).exp()


# ---------- The ᾱ schedule ----------
def alpha_bar(fn):
    """fn(tau) -> ᾱ(τ) = exp(−(0.1·τ + 9.95·τ²)), applied elementwise to the tensor tau (τ = 0 is data, τ = 1 is almost pure noise).

    Also compares against the paper's discrete schedule ∏_{s≤i}(1 − β_s) (β linear from 1e-4 to 0.02, T = 1000) at τ = i/T."""
    import torch

    name = tr("ᾱ 调度 alpha_bar", "ᾱ schedule alpha_bar")
    tau = torch.linspace(0, 1, 101)
    ok, ab = safe_call(name, fn, tau)
    if not ok:
        return False
    if not isinstance(ab, torch.Tensor) or tuple(ab.shape) != (101,):
        return report(name, False, tr(f"输入 101 个时间，应返回同形状 (101,) 的张量，实际 {getattr(ab, 'shape', ab)!r}",
                                      f"given 101 times, it should return a tensor of the same shape (101,); "
                                      f"got {getattr(ab, 'shape', ab)!r}"),
                      tr("用 torch 运算逐元素计算，不要用 math.exp",
                         "compute elementwise with torch operations, not math.exp"))
    ab = ab.double()
    if not torch.isfinite(ab).all():
        return report(name, False, tr("结果里有 NaN/inf", "the result contains NaN/inf"))
    ref = _ref_alpha_bar(tau.double())
    if torch.allclose(ab, 1 - ref, atol=1e-4):       # before the ᾱ(0) check: 1 − ᾱ is also 0 at τ = 0
        return report(name, False, tr(f"τ = 0.5 时应为 {float(ref[50]):.5f}，实际 {float(ab[50]):.5f}",
                                      f"at τ = 0.5 it should be {float(ref[50]):.5f}; got {float(ab[50]):.5f}"),
                      tr("你返回的是 1 − ᾱ（噪声方差），不是 ᾱ", "you returned 1 − ᾱ (the noise variance), not ᾱ"))
    if abs(float(ab[0]) - 1.0) > 1e-6:
        hint = tr("τ = 0 是数据，此时 ᾱ = exp(0) = 1", "τ = 0 is data, where ᾱ = exp(0) = 1")
        if float(ab[0]) < 1e-3:
            hint = tr("时间方向反了：DDPM 约定 τ = 0 是数据（ᾱ = 1）、τ = 1 是噪声（ᾱ ≈ 0）",
                      "the time direction is reversed: in the DDPM convention τ = 0 is data (ᾱ = 1) and τ = 1 is noise (ᾱ ≈ 0)")
        return report(name, False, tr(f"ᾱ(0) 应为 1，实际 {float(ab[0]):.4g}", f"ᾱ(0) should be 1; got {float(ab[0]):.4g}"), hint)
    if not bool((ab[1:] < ab[:-1]).all()):
        return report(name, False, tr("ᾱ 应随 τ 单调递减（越往后噪声越多）",
                                      "ᾱ should decrease monotonically with τ (more noise as time goes on)"))
    if not torch.allclose(ab, ref, rtol=1e-3, atol=1e-7):
        hint = tr("ᾱ(τ) = exp(−∫₀^τ β(s) ds)，β(s) = 0.1 + 19.9·s，积分得 0.1·τ + 9.95·τ²",
                  "ᾱ(τ) = exp(−∫₀^τ β(s) ds) with β(s) = 0.1 + 19.9·s; the integral is 0.1·τ + 9.95·τ²")
        if torch.allclose(ab, (-(0.1 * tau + 19.9 * tau ** 2)).exp().double(), rtol=1e-3):
            hint = tr("τ² 前的系数应是 19.9/2 = 9.95（对 β(s) = 0.1 + 19.9·s 积分时别忘了 1/2）",
                      "the coefficient of τ² should be 19.9/2 = 9.95 (don't forget the 1/2 when you integrate β(s) = 0.1 + 19.9·s)")
        return report(name, False, tr(f"τ = 0.5 时应为 {float(ref[50]):.5f}，实际 {float(ab[50]):.5f}",
                                      f"at τ = 0.5 it should be {float(ref[50]):.5f}; got {float(ab[50]):.5f}"), hint)
    beta = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
    discrete = torch.cumprod(1 - beta, 0)
    ok, ab_i = safe_call(name, fn, torch.arange(1, 1001, dtype=torch.float32) / 1000)
    if not ok:
        return False
    gap = float((ab_i.double() - discrete).abs().max())
    return report(name, gap < 2e-3, tr(f"与原文离散调度 ∏(1 − β_i) 的最大差 {gap:.4f}，应 < 0.002",
                                       f"the largest difference from the paper's discrete schedule ∏(1 − β_i) is "
                                       f"{gap:.4f}; it should be < 0.002"))


def half_time(data_coef, t_matched):
    """E1b: the data coefficient √ᾱ(0.5) at τ = 0.5, and the FM time with the same noise level, t = generative.ddpm_to_fm_time(ᾱ(0.5)).

    The reference values are computed here from the formula and not written into the notebook: the
    exercise asks you to estimate first and then compute with code."""
    name = tr("E1b：τ = 0.5 的数据系数与噪声水平相同的 FM 时间",
              "E1b: data coefficient at τ = 0.5 and the FM time with the same noise level")
    try:
        c, t = float(data_coef), float(t_matched)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：data_coef 与 t_matched", "pass two numbers: data_coef and t_matched"),
                      tr("用 float(...) 把张量转成数", "use float(...) to turn a tensor into a number"))
    if not (math.isfinite(c) and math.isfinite(t)):
        return report(name, False, tr(f"两个数都应是有限数，实际 {c}、{t}", f"both numbers should be finite; got {c}, {t}"))
    ab = math.exp(-(0.1 * 0.5 + 9.95 * 0.5 ** 2))
    want_c = math.sqrt(ab)

    def fm_time(a):                                  # = generative.ddpm_to_fm_time(a)
        return math.sqrt(a) / (math.sqrt(a) + math.sqrt(1 - a))

    want_t = fm_time(ab)
    if abs(c - want_c) > 1e-3:
        hint = tr("数据系数是 √ᾱ(0.5)：先算 alpha_bar(0.5)，再开根号",
                  "the data coefficient is √ᾱ(0.5): compute alpha_bar(0.5) first, then take the square root")
        if abs(c - ab) < 1e-3:
            hint = tr("你给的是 ᾱ(0.5) 本身；数据系数是 √ᾱ，别忘了开根号",
                      "you gave ᾱ(0.5) itself; the data coefficient is √ᾱ, so don't forget the square root")
        elif abs(c - math.sqrt(1 - ab)) < 1e-3:
            hint = tr("你给的是噪声系数 √(1 − ᾱ)；数据系数是 √ᾱ",
                      "you gave the noise coefficient √(1 − ᾱ); the data coefficient is √ᾱ")
        return report(name, False, tr(f"data_coef = {c:.4f} 不对", f"data_coef = {c:.4f} is wrong"), hint)
    if abs(t - want_t) > 1e-3:
        hint = tr("t_matched = generative.ddpm_to_fm_time(alpha_bar(0.5))——传进去的是 ᾱ",
                  "t_matched = generative.ddpm_to_fm_time(alpha_bar(0.5)): what you pass in is ᾱ")
        if abs(t - 0.5) < 1e-3:
            hint = tr("t = 0.5 正是把 τ = 0.5 当成 ᾱ 传进去的结果（也恰好等于'直接翻转' 1 − τ）；"
                      "ddpm_to_fm_time 要的是 ᾱ(0.5)，不是 τ",
                      "t = 0.5 is exactly what you get by passing τ = 0.5 in as if it were ᾱ (it also happens "
                      "to equal the 'just flip it' answer 1 − τ); ddpm_to_fm_time wants ᾱ(0.5), not τ")
        elif abs(t - fm_time(want_c)) < 1e-3:
            hint = tr("你把 √ᾱ（数据系数）传了进去；ddpm_to_fm_time 要的是 ᾱ 本身",
                      "you passed in √ᾱ (the data coefficient); ddpm_to_fm_time wants ᾱ itself")
        return report(name, False, tr(f"t_matched = {t:.4f} 不对", f"t_matched = {t:.4f} is wrong"), hint)
    return report(name, True)


# ---------- Forward noising ----------
def ddpm_forward(fn):
    """fn(x0, alpha_bar) -> (x_t, eps): internally samples eps ~ N(0, I) and returns x_t = √ᾱ·x0 + √(1−ᾱ)·eps along with the eps it used.

    alpha_bar is a tensor that broadcasts with x0 (e.g. (B, 1)). Checks the formula, the statistics
    (mean √ᾱ·x0, variance 1−ᾱ), and broadcasting."""
    import torch

    name = tr("DDPM 前向加噪 ddpm_forward", "DDPM forward noising ddpm_forward")
    torch.manual_seed(0)
    B = 40000
    x0 = torch.full((B, 2), 2.0)
    ab = torch.full((B, 1), 0.25)
    ok, out = safe_call(name, fn, x0, ab)
    if not ok:
        return False
    if not (isinstance(out, (tuple, list)) and len(out) == 2):
        return report(name, False, tr("应返回两个张量 (x_t, eps)", "should return two tensors (x_t, eps)"), "return x_t, eps")
    xt, eps = out
    if tuple(getattr(xt, "shape", ())) != (B, 2) or tuple(getattr(eps, "shape", ())) != (B, 2):
        return report(name, False, tr(f"x_t 与 eps 都应与 x0 同形状 ({B}, 2)",
                                      f"x_t and eps should both have the same shape as x0, ({B}, 2)"))
    if not torch.allclose(xt, 0.5 * x0 + math.sqrt(0.75) * eps, atol=1e-5):
        hint = "x_t = √ᾱ·x0 + √(1−ᾱ)·eps"
        if torch.allclose(xt, 0.25 * x0 + 0.75 * eps, atol=1e-5):
            hint = tr("系数要开根号：√ᾱ 与 √(1−ᾱ)（保证 x_t 的方差在数据方差为 1 时保持为 1）",
                      "the coefficients need square roots: √ᾱ and √(1−ᾱ) (so that x_t keeps variance 1 when the data has variance 1)")
        elif torch.allclose(xt, math.sqrt(0.75) * x0 + 0.5 * eps, atol=1e-5):
            hint = tr("数据与噪声的系数对调了：数据乘 √ᾱ，噪声乘 √(1−ᾱ)",
                      "the data and noise coefficients are swapped: the data gets √ᾱ and the noise gets √(1−ᾱ)")
        return report(name, False, tr("返回的 x_t 与 eps 不满足 x_t = √ᾱ·x0 + √(1−ᾱ)·eps",
                                      "the returned x_t and eps don't satisfy x_t = √ᾱ·x0 + √(1−ᾱ)·eps"), hint)
    m, s = float(eps.mean()), float(eps.std())
    if abs(m) > 0.02 or abs(s - 1) > 0.02:
        return report(name, False, tr(f"eps 应是标准正态噪声（均值 0、标准差 1），实际均值 {m:.3f}、标准差 {s:.3f}",
                                      f"eps should be standard normal noise (mean 0, standard deviation 1); got mean "
                                      f"{m:.3f}, standard deviation {s:.3f}"),
                      "eps = torch.randn_like(x0)")
    mt, st = float(xt.mean()), float(xt.std())
    if abs(mt - 1.0) > 0.02 or abs(st - math.sqrt(0.75)) > 0.02:
        return report(name, False, tr(f"ᾱ = 0.25、x0 = 2 时 x_t 的均值应 ≈ 1.0、标准差 ≈ {math.sqrt(0.75):.3f}，"
                                      f"实际 {mt:.3f}、{st:.3f}",
                                      f"with ᾱ = 0.25 and x0 = 2, x_t should have mean ≈ 1.0 and standard deviation "
                                      f"≈ {math.sqrt(0.75):.3f}; got {mt:.3f}, {st:.3f}"))
    abs_ = torch.tensor([[1.0], [0.5], [1e-4]])
    ok, out = safe_call(name, fn, torch.ones(3, 2), abs_)
    if not ok:
        return False
    xt, eps = out
    if not torch.allclose(xt[0], torch.ones(2), atol=1e-6):
        return report(name, False, tr("ᾱ = 1 时 x_t 应恰好等于 x0（还没加噪）",
                                      "at ᾱ = 1, x_t should equal x0 exactly (no noise added yet)"),
                      tr("每一行用自己的 ᾱ：形状 (B, 1) 会广播", "each row uses its own ᾱ: shape (B, 1) broadcasts"))
    return report(name, True)


# ---------- Converting between parameterizations ----------
def param_conversion(eps_to_data_ddpm, velocity_to_eps_fm, velocity_to_data_fm):
    """Three hand-written conversion functions, reconciled against the toolkit's generative.convert_prediction:

    - eps_to_data_ddpm(eps, x_t, alpha_bar) -> data = (x_t − √(1−ᾱ)·eps)/√ᾱ   (DDPM convention)
    - velocity_to_eps_fm(u, x_t, t) -> eps = x_t − t·u                        (FM convention, u = data − eps)
    - velocity_to_data_fm(u, x_t, t) -> data = x_t + (1 − t)·u                (FM convention)"""
    import torch
    from zero2researcher import generative

    name = tr("参数化换算（与工具包对账）", "Parameterization conversions (checked against the toolkit)")
    torch.manual_seed(0)
    data, eps = torch.randn(500, 2) * 2 + 1, torch.randn(500, 2)
    t = torch.rand(500, 1) * 0.98 + 0.01
    ab = generative.fm_to_ddpm_time(t)
    x_fm = t * data + (1 - t) * eps
    x_vp = ab.sqrt() * data + (1 - ab).sqrt() * eps
    u = data - eps
    cases = [
        ("eps_to_data_ddpm", eps_to_data_ddpm, (eps, x_vp, ab),
         generative.convert_prediction(eps, x_vp, "eps", "data", alpha_bar=ab), data,
         "data = (x_t − √(1−ᾱ)·eps) / √ᾱ"),
        ("velocity_to_eps_fm", velocity_to_eps_fm, (u, x_fm, t),
         generative.convert_prediction(u, x_fm, "velocity", "eps", t_fm=t), eps,
         tr("x_t = t·data + (1−t)·eps 且 u = data − eps，消去 data：eps = x_t − t·u",
            "x_t = t·data + (1−t)·eps and u = data − eps; eliminate data: eps = x_t − t·u")),
        ("velocity_to_data_fm", velocity_to_data_fm, (u, x_fm, t),
         generative.convert_prediction(u, x_fm, "velocity", "data", t_fm=t), data,
         tr("消去 eps：data = x_t + (1 − t)·u", "eliminate eps: data = x_t + (1 − t)·u")),
    ]
    for fname, f, args, toolkit, truth, hint in cases:
        ok, got = safe_call(tr(f"{name}：{fname}", f"{name}: {fname}"), f, *args)
        if not ok:
            return False
        if not isinstance(got, torch.Tensor) or got.shape != truth.shape:
            return report(name, False, tr(f"{fname} 应返回形状 {tuple(truth.shape)} 的张量，实际 {getattr(got, 'shape', got)!r}",
                                          f"{fname} should return a tensor of shape {tuple(truth.shape)}; "
                                          f"got {getattr(got, 'shape', got)!r}"))
        if not torch.allclose(toolkit, truth, atol=1e-3):   # self-check of the toolkit itself
            return report(name, False, tr("工具包换算与真值不符——请把这条信息报到课程仓库的 Issues",
                                          "the toolkit's conversion doesn't match the ground truth; please report "
                                          "this message in the course repo's Issues"))
        err = float((got - toolkit).abs().max())
        if err > 1e-3:
            return report(name, False, tr(f"{fname} 与工具包结果的最大差 {err:.4f}",
                                          f"{fname} differs from the toolkit's result by up to {err:.4f}"), hint)
    return report(name, True)


# ---------- ε ↔ score (E3c) ----------
def _gauss_case(conv, n=400, seed=0):
    """When data ~ N(m, s²I), x_t is still Gaussian and three quantities have closed forms (the ground truth doesn't depend on any network):
    the score ∇log p_t(x) = −(x − a·m)/v, E[ε | x_t] = σ(x − a·m)/v, E[data | x_t] = m + a·s²(x − a·m)/v,
    where v = a²s² + σ². FM: a = t, σ = 1 − t; DDPM: a = √ᾱ, σ = √(1 − ᾱ) (with ᾱ chosen to have the same SNR as t).
    Returns (x, time argument, a, σ, score, E[ε|x], E[data|x])."""
    import torch
    from zero2researcher import generative

    g = torch.Generator().manual_seed(seed)
    m, s = torch.tensor([1.0, -2.0]), 1.5
    t = torch.rand(n, 1, generator=g) * 0.9 + 0.05
    if conv == "fm":
        a, sig, time_arg = t, 1 - t, t
    else:
        ab = generative.fm_to_ddpm_time(t)
        a, sig, time_arg = ab.sqrt(), (1 - ab).sqrt(), ab
    x = a * (m + s * torch.randn(n, 2, generator=g)) + sig * torch.randn(n, 2, generator=g)
    v = a ** 2 * s ** 2 + sig ** 2
    return (x, time_arg, a, sig, -(x - a * m) / v, sig * (x - a * m) / v,
            m + a * s ** 2 * (x - a * m) / v)


def _close(got, want, tol=1e-4):
    import torch

    return bool(got.shape == want.shape and torch.allclose(got, want, atol=tol, rtol=tol))


def score_conversion(eps_to_score_fm, eps_to_score_ddpm):
    """E3c: eps_to_score_fm(eps, t) -> −eps/(1 − t); eps_to_score_ddpm(eps, ab) -> −eps/√(1 − ᾱ).

    Hands the "optimal" noise prediction E[ε | x_t] (which has a closed form for Gaussian data) to your
    functions; the result should equal the exact score ∇log p_t(x_t) (atol = rtol = 1e-4). Specifically
    recognizes: a flipped sign, dividing by σ² (in DDPM, a missing square root), and dividing by the data
    coefficient a (writing t in FM)."""
    import torch

    name = tr("ε → score 的换算", "ε → score conversion")
    for conv, fn, label in (("fm", eps_to_score_fm, "eps_to_score_fm"),
                            ("ddpm", eps_to_score_ddpm, "eps_to_score_ddpm")):
        x, targ, a, sig, score, eps_post, _ = _gauss_case(conv)
        ok, got = safe_call(tr(f"{name}：{label}", f"{name}: {label}"), fn, eps_post, targ)
        if not ok:
            return False
        if not isinstance(got, torch.Tensor) or got.shape != score.shape:
            return report(name, False, tr(f"{label} 应返回形状 {tuple(score.shape)} 的张量，实际 {getattr(got, 'shape', got)!r}",
                                          f"{label} should return a tensor of shape {tuple(score.shape)}; "
                                          f"got {getattr(got, 'shape', got)!r}"),
                          tr("逐元素运算即可：eps 是 (n, 2)，时间是 (n, 1)，会自动广播",
                             "elementwise operations are enough: eps is (n, 2) and the time is (n, 1), which broadcasts automatically"))
        got = got.float()
        if _close(got, score):
            continue
        hint = tr("score = −ε / σ，σ 是 x_t 里噪声的系数（FM：1 − t；DDPM：√(1 − ᾱ)）",
                  "score = −ε / σ, where σ is the coefficient of the noise in x_t (FM: 1 − t; DDPM: √(1 − ᾱ))")
        if _close(got, -score):
            hint = tr("符号反了：score 指向“密度更高”的方向，也就是把噪声减掉的方向，所以前面有负号",
                      "the sign is flipped: the score points toward higher density, which is the direction that "
                      "removes the noise, hence the minus sign")
        elif _close(got, score / sig):
            hint = (tr("除了 σ²：条件密度对 x 求导得 −(x − a·data)/σ²，但 x − a·data = σ·ε，约掉一个 σ，只剩 −ε/σ",
                       "you divided by σ²: differentiating the conditional density with respect to x gives "
                       "−(x − a·data)/σ², but x − a·data = σ·ε, so one σ cancels and only −ε/σ is left")
                    + (tr("。DDPM 里 1 − ᾱ 正是 σ²——σ = √(1 − ᾱ)，别漏了开方",
                          ". In DDPM, 1 − ᾱ is exactly σ², so σ = √(1 − ᾱ); don't drop the square root")
                       if conv == "ddpm" else ""))
        elif _close(got, -eps_post / a):
            hint = tr("除错了系数：要除以噪声的系数 σ，不是数据的系数 a",
                      "you divided by the wrong coefficient: divide by the noise coefficient σ, not the data coefficient a") + (
                tr("（FM 里 σ = 1 − t，不是 t）", " (in FM, σ = 1 − t, not t)") if conv == "fm"
                else tr("（σ = √(1 − ᾱ)，不是 √ᾱ）", " (σ = √(1 − ᾱ), not √ᾱ)"))
        elif _close(got, -eps_post):
            hint = tr("忘了除以 σ：ε 是标准正态的“单位”噪声，score 还要除以它在 x_t 里的系数 σ",
                      "you forgot to divide by σ: ε is standard normal \"unit\" noise, and the score also has to "
                      "be divided by its coefficient σ in x_t")
        err = float((got - score).abs().max())
        return report(name, False, tr(f"{label}：与精确 score 的最大差 {err:.4f}",
                                      f"{label}: differs from the exact score by up to {err:.4f}"), hint)
    return report(name, True)


def tweedie(score_to_data):
    """E3c: score_to_data(score, x_t, a, sigma) -> (x_t + σ²·score) / a (Tweedie's formula: the optimal denoised result from the score).

    Hands the exact score for Gaussian data to your function; the result should equal the closed-form
    E[data | x_t] (checked once per convention, tolerance 1e-3)."""
    import torch

    name = tr("Tweedie：由 score 求去噪结果 score_to_data", "Tweedie: denoised result from the score score_to_data")
    for conv in ("fm", "ddpm"):
        x, _, a, sig, score, _, data_post = _gauss_case(conv, seed=1)
        ok, got = safe_call(name, score_to_data, score, x, a, sig)
        if not ok:
            return False
        if not isinstance(got, torch.Tensor) or got.shape != data_post.shape:
            return report(name, False, tr(f"应返回形状 {tuple(data_post.shape)} 的张量，实际 {getattr(got, 'shape', got)!r}",
                                          f"should return a tensor of shape {tuple(data_post.shape)}; "
                                          f"got {getattr(got, 'shape', got)!r}"))
        got = got.float()
        if _close(got, data_post, 1e-3):
            continue
        hint = tr("先由 score 求噪声 ε = −σ·score，再像 E3 的 eps_to_data 那样求数据：(x_t − σ·ε)/a",
                  "first get the noise from the score, ε = −σ·score, then get the data as in E3's eps_to_data: (x_t − σ·ε)/a")
        if _close(got, (x + sig * score) / a, 1e-3):
            hint = tr("σ 少乘了一次：ε = −σ·score，再乘上 x_t 里噪声的系数 σ，一共是 σ²",
                      "you're one factor of σ short: ε = −σ·score, then multiply by the noise coefficient σ in x_t, so σ² in total")
        elif _close(got, (x - sig ** 2 * score) / a, 1e-3):
            hint = tr("符号反了：ε = −σ·score，所以 x_t − σ·ε = x_t + σ²·score",
                      "the sign is flipped: ε = −σ·score, so x_t − σ·ε = x_t + σ²·score")
        elif _close(got, x + sig ** 2 * score, 1e-3):
            hint = tr("还要除以数据的系数 a：x_t 里的数据被缩放过",
                      "you still need to divide by the data coefficient a: the data inside x_t has been scaled")
        err = float((got - data_post).abs().max())
        return report(name, False, tr(f"与高斯数据下精确的 E[data | x_t] 最大差 {err:.4f}（{conv.upper()} 约定）",
                                      f"differs from the exact E[data | x_t] for Gaussian data by up to {err:.4f} "
                                      f"({conv.upper()} convention)"), hint)
    return report(name, True)


def score_scale_ratio(ratio, alpha_bar):
    """E3c: the same (data, ε) pair in the two languages, FM (t) and DDPM (the ᾱ with the same SNR as t), has the same ε,
    but the scores differ by a factor: ratio = s_FM / s_DDPM should equal √ᾱ + √(1 − ᾱ) (rtol 1e-3)."""
    import torch

    name = tr("两种约定下 score 的比值", "Ratio of the scores under the two conventions")
    try:
        r = torch.as_tensor(ratio).detach().float()
        ab = torch.as_tensor(alpha_bar).detach().float()
        want = (ab.sqrt() + (1 - ab).sqrt()).expand_as(r)
    except (TypeError, ValueError, RuntimeError):
        return report(name, False, tr("应传入比值张量 ratio 与对应的 ᾱ（形状能广播，例如 (n, 2) 与 (n, 1)）",
                                      "pass the ratio tensor ratio and the matching ᾱ (with shapes that broadcast, "
                                      "e.g. (n, 2) and (n, 1))"))
    if not torch.isfinite(r).all():
        return report(name, False, tr("比值里有 NaN / inf", "the ratio contains NaN / inf"),
                      tr("两个 score 都由同一个 eps 算出、逐元素相除；检查 σ 有没有算成 0",
                         "compute both scores from the same eps and divide elementwise; check whether σ came out as 0"))
    if torch.allclose(r, want, rtol=1e-3):
        return report(name, True)
    hint = tr("FM 状态 = DDPM 状态 ÷ (√ᾱ + √(1 − ᾱ))：x 缩小 k 倍，密度的梯度就放大 k 倍",
              "FM state = DDPM state ÷ (√ᾱ + √(1 − ᾱ)): shrink x by a factor k and the gradient of the density grows by a factor k")
    if torch.allclose(r, 1 / want, rtol=1e-3):
        hint = tr("比值倒过来了：题目要的是 s_FM / s_DDPM", "the ratio is upside down: the exercise asks for s_FM / s_DDPM")
    elif torch.allclose(r, torch.ones_like(r), atol=1e-3):
        hint = tr("两个 score 一样——ε 相同，但两套约定里噪声的系数 σ 不同（FM：1 − t；DDPM：√(1 − ᾱ)），"
                  "检查两个函数是不是用了同一个 σ",
                  "the two scores are the same. ε is the same, but the noise coefficient σ differs between the "
                  "two conventions (FM: 1 − t; DDPM: √(1 − ᾱ)); check whether both functions used the same σ")
    i = int((r - want).abs().flatten().argmax())
    return report(name, False, tr(f"期望 √ᾱ + √(1 − ᾱ)（这一项是 {float(want.flatten()[i]):.4f}），实际 {float(r.flatten()[i]):.4f}",
                                  f"expected √ᾱ + √(1 − ᾱ) (for this entry {float(want.flatten()[i]):.4f}); "
                                  f"got {float(r.flatten()[i]):.4f}"),
                  hint)


# ---------- Classifier-free guidance ----------
def cfg_combine(fn):
    """fn(pred_cond, pred_uncond, w) -> (1 + w)·pred_cond − w·pred_uncond (Ho & Salimans convention)."""
    import torch

    name = tr("CFG 组合公式 cfg_combine", "CFG combination formula cfg_combine")
    torch.manual_seed(0)
    c, u = torch.randn(8, 2), torch.randn(8, 2)
    # Check w = 1 first: at w = 0 the "MIT convention" and "cond / uncond swapped" give the same result (both uncond), so the two mistakes can't be told apart
    for w in (1.0, 3.0, 0.5, 0.0):
        ok, g = safe_call(name, fn, c, u, w)
        if not ok:
            return False
        if not isinstance(g, torch.Tensor) or g.shape != c.shape:
            return report(name, False, tr(f"应返回与预测同形状 {tuple(c.shape)} 的张量",
                                          f"should return a tensor with the same shape as the predictions, {tuple(c.shape)}"))
        want = (1 + w) * c - w * u
        if not torch.allclose(g, want, atol=1e-6):
            hint = "guided = (1 + w)·cond − w·uncond"
            if torch.allclose(g, (1 - w) * u + w * c, atol=1e-6):
                hint = tr("你用的是 MIT 讲义的约定 (1 − w)·uncond + w·cond（w = 1 才是不加引导）。"
                          "本课程统一用 Ho & Salimans 原文约定：w = 0 不加引导，w_MIT = 1 + w_Ho",
                          "you used the MIT lecture-notes convention (1 − w)·uncond + w·cond (where w = 1 means no "
                          "guidance). This course always uses the original Ho & Salimans convention: w = 0 means "
                          "no guidance, and w_MIT = 1 + w_Ho")
            elif torch.allclose(g, (1 + w) * u - w * c, atol=1e-6):
                hint = tr("cond 与 uncond 对调了：放大的是条件预测，减去的是无条件预测",
                          "cond and uncond are swapped: the conditional prediction is the one amplified, the "
                          "unconditional one is subtracted")
            msg = tr(f"w = {w:g} 时结果不对", f"wrong result at w = {w:g}") + (
                tr("（w = 0 应原样返回条件预测）", " (at w = 0 it should return the conditional prediction unchanged)")
                if w == 0 else "")
            return report(name, False, msg, hint)
    return report(name, True)


# ---------- Research experiment 4: structure check ----------
def fm_vs_ddpm_results(results):
    """Expected structure: results[dataset name][method][sampling steps] = {"ed": [3 seeds], "precision": [3 seeds]},
    with methods exactly {"FM", "DDPM"}, steps exactly {2, 5, 20, 100}, and at least one dataset.
    Also checks one sanity condition: for each method, the energy distance at 100 steps is below that at 2 steps."""
    name = tr("FM vs DDPM 受控对比的结果结构", "Structure of the FM vs DDPM controlled comparison results")
    if not isinstance(results, dict) or not results:
        return report(name, False, tr(f"results 应是非空 dict（键 = 数据集名），实际 {type(results).__name__}",
                                      f"results should be a non-empty dict (keys = dataset names); got {type(results).__name__}"))
    for ds, by_method in results.items():
        if not isinstance(by_method, dict) or set(by_method) != set(METHODS):
            got = sorted(by_method) if isinstance(by_method, dict) else by_method
            return report(name, False, tr(f"results[{ds!r}] 的键应恰为 {METHODS}，实际 {got!r}",
                                          f"the keys of results[{ds!r}] should be exactly {METHODS}; got {got!r}"))
        for method, by_steps in by_method.items():
            where = f"results[{ds!r}][{method!r}]"
            if not isinstance(by_steps, dict):
                return report(name, False, tr(f"{where} 应是 {{步数: {{'ed': [...], 'precision': [...]}}}}",
                                              f"{where} should be {{steps: {{'ed': [...], 'precision': [...]}}}}"))
            try:
                got = sorted(int(k) for k in by_steps)
            except (TypeError, ValueError):
                return report(name, False, tr(f"{where} 的键应是采样步数（整数），实际 {list(by_steps)!r}",
                                              f"the keys of {where} should be sampling step counts (integers); "
                                              f"got {list(by_steps)!r}"))
            if got != sorted(STEPS):
                return report(name, False, tr(f"{where} 应恰好包含步数 {STEPS}，实际 {got}",
                                              f"{where} should contain exactly the step counts {STEPS}; got {got}"))
            means = {}
            for k, v in by_steps.items():
                if not isinstance(v, dict) or not {"ed", "precision"} <= set(v):
                    return report(name, False, tr(f"{where}[{k}] 应是含 'ed' 与 'precision' 两个列表的 dict",
                                                  f"{where}[{k}] should be a dict with two lists, 'ed' and 'precision'"))
                for key in ("ed", "precision"):
                    vals = [float(x) for x in v[key]]
                    if len(vals) != N_SEEDS:
                        return report(name, False, tr(f"{where}[{k}]['{key}'] 应有 {N_SEEDS} 个种子的结果，实际 {len(vals)} 个",
                                                      f"{where}[{k}]['{key}'] should have results for {N_SEEDS} seeds; "
                                                      f"got {len(vals)}"),
                                      tr("FM 与 DDPM 用同样的 3 个种子（同一种子 → 同样的初始化与数据流）",
                                         "use the same 3 seeds for FM and DDPM (same seed → same initialization and data stream)"))
                    if not all(np.isfinite(vals)):
                        return report(name, False, tr(f"{where}[{k}]['{key}'] 里有非有限数：{vals}",
                                                      f"{where}[{k}]['{key}'] contains non-finite values: {vals}"),
                                      tr("DDPM 祖先采样在 2 步时会把误差放大几十倍，但不应出现 NaN——检查 ᾱ 是否写对、是否除以了 0",
                                         "DDPM ancestral sampling magnifies errors dozens of times at 2 steps, but it "
                                         "shouldn't produce NaN: check that ᾱ is correct and that nothing divides by 0"))
                if not all(0.0 <= float(p) <= 1.0 for p in v["precision"]):
                    return report(name, False, tr(f"{where}[{k}]['precision'] 应在 [0, 1] 内",
                                                  f"{where}[{k}]['precision'] should be within [0, 1]"))
                means[int(k)] = float(np.mean([float(x) for x in v["ed"]]))
            if not means[100] < means[2]:
                return report(name, False, tr(f"{ds} / {method}：100 步的能量距离（{means[100]:.4f}）应小于 2 步（{means[2]:.4f}）",
                                              f"{ds} / {method}: the energy distance at 100 steps ({means[100]:.4f}) "
                                              f"should be smaller than at 2 steps ({means[2]:.4f})"),
                              tr("检查采样器：FM 从 t=0 积分到 1；DDPM 从 τ=1 走到 0，模型收到的是 DDPM 时间 τ",
                                 "check the samplers: FM integrates from t=0 to 1; DDPM goes from τ=1 to 0, and the "
                                 "model receives the DDPM time τ"))
    return report(name, True)


def guidance_tradeoff(results):
    """Expected structure: results[w] = {"frac_target": fraction classified as the target digit, "class_entropy": normalized
    entropy of the histogram of predicted classes, "diversity": mean pairwise pixel distance between same-class samples},
    with w exactly {0, 1, 3} (Ho & Salimans convention).

    Checks: the values are valid; the "fraction classified as the target" doesn't decrease with w
    (allowing 0.03 of noise); at w = 0 it is already clearly above the 0.1 of random guessing."""
    name = tr("guidance 强度的权衡", "Guidance-strength trade-off")
    if not isinstance(results, dict):
        return report(name, False, tr(f"results 应是 dict（键 = w），实际 {type(results).__name__}",
                                      f"results should be a dict (keys = w); got {type(results).__name__}"))
    try:
        keys = sorted(float(k) for k in results)
    except (TypeError, ValueError):
        return report(name, False, tr(f"键应是 guidance 强度 w 的数值，实际 {list(results)!r}",
                                      f"the keys should be numeric guidance strengths w; got {list(results)!r}"))
    if keys != [float(w) for w in WS]:
        return report(name, False, tr(f"应恰好包含 w ∈ {WS}（Ho 约定），实际 {keys}",
                                      f"should contain exactly w ∈ {WS} (Ho convention); got {keys}"),
                      tr("如果你写的是 1、2、4，那是 MIT 约定（w_MIT = 1 + w_Ho）",
                         "if you wrote 1, 2, 4, that's the MIT convention (w_MIT = 1 + w_Ho)"))
    rows = {float(k): v for k, v in results.items()}
    for w in sorted(rows):
        v = rows[w]
        if not isinstance(v, dict) or not {"frac_target", "class_entropy", "diversity"} <= set(v):
            return report(name, False, tr(f"results[{w:g}] 应是含 frac_target / class_entropy / diversity 的 dict",
                                          f"results[{w:g}] should be a dict with frac_target / class_entropy / diversity"))
        try:
            f, e, d = float(v["frac_target"]), float(v["class_entropy"]), float(v["diversity"])
        except (TypeError, ValueError):
            return report(name, False, tr(f"results[{w:g}] 里的三个值都应是数",
                                          f"all three values in results[{w:g}] should be numbers"))
        if not (0 <= f <= 1 and 0 <= e <= 1 + 1e-9 and np.isfinite(d) and d > 0):
            return report(name, False, tr(f"results[{w:g}] 数值不合法：frac_target {f}、class_entropy {e}、diversity {d}",
                                          f"invalid values in results[{w:g}]: frac_target {f}, class_entropy {e}, diversity {d}"),
                          tr("frac_target 与 class_entropy 都在 [0, 1]；diversity 是正的像素距离",
                             "frac_target and class_entropy are both in [0, 1]; diversity is a positive pixel distance"))
    fr = [float(rows[float(w)]["frac_target"]) for w in WS]
    if fr[0] < 0.3:
        return report(name, False, tr(f"w = 0（纯条件模型）时判为目标的比例只有 {fr[0]:.3f}，几乎和随机猜（0.1）一样",
                                      f"at w = 0 (the plain conditional model) only {fr[0]:.3f} are classified as the "
                                      f"target, almost the same as random guessing (0.1)"),
                      tr("检查训练时是否真的把类别 y 传进了模型、null 类别是否只占 p_uncond 的比例、"
                         "采样时传的是目标类别而不是 null",
                         "check that training really passes the class y into the model, that the null class makes "
                         "up only a p_uncond fraction, and that sampling passes the target class rather than null"))
    ok = all(b >= a - 0.03 for a, b in zip(fr, fr[1:]))
    return report(name, ok, tr(f"判为目标的比例应随 w 增大而不减，实际 w=0/1/3：{fr[0]:.3f} / {fr[1]:.3f} / {fr[2]:.3f}",
                               f"the fraction classified as the target shouldn't decrease as w grows; got "
                               f"w=0/1/3: {fr[0]:.3f} / {fr[1]:.3f} / {fr[2]:.3f}"),
                  tr("检查组合公式 (1 + w)·cond − w·uncond，以及 uncond 是否用 null 类别（= num_classes）算出",
                     "check the combination formula (1 + w)·cond − w·uncond, and that uncond is computed with the "
                     "null class (= num_classes)"))


def noise_control(frac, entropy):
    """Negative control: hand **pure Gaussian noise** (the sampler's starting point) straight to the classifier.

    frac: the fraction of pure noise classified as its most common class (= max(pred_counts) / number of samples);
    entropy: the normalized entropy of the histogram of predicted classes for pure noise (class_entropy from classifier_scores).
    Measured on our machine (14×14 classifier): most noise is classified as one and the same digit (usually 8),
    frac ≈ 0.55–0.95, entropy ≈ 0.1–0.45, while real digits have entropy ≈ 0.99. Passing this check shows you
    really ran the control on pure noise: "the classifier is very confident" doesn't prove the samples are good digits."""
    name = tr("纯噪声阴性对照", "Pure-noise negative control")
    try:
        f, e = float(frac), float(entropy)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：纯噪声被判成最常见类别的比例、预测类别直方图的归一化熵",
                                      "pass two numbers: the fraction of pure noise classified as the most common "
                                      "class, and the normalized entropy of the predicted-class histogram"))
    if not (0 <= f <= 1 and 0 <= e <= 1 + 1e-9):
        return report(name, False, tr(f"两个数都应在 [0, 1] 内，实际 {f}、{e}", f"both numbers should be in [0, 1]; got {f}, {e}"))
    if e > 0.8 or f < 0.25:
        return report(name, False, tr(f"类别熵 {e:.3f}、最常见类别占 {f:.3f}——这更像真实数字或生成样本，不像纯噪声",
                                      f"class entropy {e:.3f} and most-common-class fraction {f:.3f}: this looks "
                                      f"more like real digits or generated samples than pure noise"),
                      tr("阴性对照的输入是 torch.randn(...) 的纯噪声（与采样器的起点相同），不要传生成样本；"
                         "frac 用 max(pred_counts) / 样本数",
                         "the negative control's input is pure noise from torch.randn(...) (the same as the "
                         "sampler's starting point), not generated samples; frac is max(pred_counts) / number of samples"))
    return report(name, True)
