"""Week 16 self-checks. Usage: from zero2researcher.checks import week16 as ck; ck.euler_integrate(euler_integrate)

Function exercises pass the function itself (no parentheses), e.g. ck.fm_loss(fm_loss); the other
checks take the result you computed.

This week's convention (MIT 6.S184 lecture notes §3.3 Algorithm 3, Holderrieth & Erives, arXiv:2506.02070):
x0 is noise and x1 is data, the linear path is x_t = (1 − t)·x0 + t·x1, **t = 0 is noise and t = 1 is data**;
the conditional velocity target is x1 − x0; the loss is the mean squared error between the network output and the target.
Euler's method (lecture notes §2.1 Algorithm 1): x_{t+h} = x_t + h·u(x_t, t), and each step uses the time at
**the start of that step**.
Training results are checked against plausible ranges, based on measurements on our machine ± a margin.
torch is imported only inside functions.
"""
import math

import numpy as np

from .. import tr
from . import report, safe_call

STEPS = (2, 5, 20, 100)
N_SEEDS = 3


def _in_range(name, value, lo, hi, hint=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(value).__name__}",
                                      f"expected a number, got {type(value).__name__}"))
    if not np.isfinite(v):
        return report(name, False, tr(f"数值不是有限数（{v}），训练或采样大概率发散了",
                                      f"the value is not finite ({v}); training or sampling most likely diverged"), hint)
    return report(name, lo <= v <= hi, tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}",
                                          f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


# ---------- Euler's method ----------
def euler_integrate(fn):
    """fn(u, x0, n_steps, t_start=0.0, t_end=1.0) -> trajectory tensor of shape (n_steps + 1, *x0.shape).

    u(x, t) is the velocity field (t is a number); row 0 of the trajectory is x0 and the last row is
    the endpoint. Checked with three velocity fields that have closed-form solutions."""
    import torch

    name = tr("欧拉法 euler_integrate", "Euler's method euler_integrate")
    torch.manual_seed(0)
    x0 = torch.randn(50, 2)
    c = torch.tensor([1.0, -2.0])
    ok, path = safe_call(name, fn, lambda x, t: c.expand_as(x), x0, 10)
    if not ok:
        return False
    if not isinstance(path, torch.Tensor) or tuple(path.shape) != (11, 50, 2):
        return report(name, False, tr(f"x0 形状 (50, 2)、n_steps=10 时应返回 (11, 50, 2) 的轨迹，实际 "
                                      f"{getattr(path, 'shape', type(path).__name__)}",
                                      f"with x0 of shape (50, 2) and n_steps=10, the trajectory should be (11, 50, 2); got "
                                      f"{getattr(path, 'shape', type(path).__name__)}"),
                      tr("把起点和每一步之后的 x 都存进列表，最后 torch.stack(path)：共 n_steps + 1 个状态",
                         "store the starting point and the x after every step in a list, then torch.stack(path): "
                         "n_steps + 1 states in all"))
    if not torch.allclose(path[0], x0):
        return report(name, False, tr("轨迹的第 0 行应该就是起点 x0", "row 0 of the trajectory should be the starting point x0"))
    if not torch.allclose(path[-1], x0 + c, atol=1e-5):
        return report(name, False, tr("常速度场 u = (1, −2) 从 t=0 走到 t=1，终点应是 x0 + (1, −2)",
                                      "with the constant velocity field u = (1, −2) from t=0 to t=1, the endpoint should be x0 + (1, −2)"),
                      tr("步长 h = (t_end − t_start) / n_steps；每步 x ← x + h·u(x, t)",
                         "step size h = (t_end − t_start) / n_steps; each step x ← x + h·u(x, t)"))
    # Linear decay u = −x: Euler's exact result is x0·(1 − h)^n, which approaches the closed form x0·e^{−1} for large n
    ok, path = safe_call(name, fn, lambda x, t: -x, x0, 10)
    if not ok:
        return False
    if not torch.allclose(path[-1], x0 * 0.9 ** 10, atol=1e-5):
        return report(name, False, tr("u = −x、10 步时，欧拉法的终点应恰好是 x0·0.9^10",
                                      "with u = −x and 10 steps, Euler's endpoint should be exactly x0·0.9^10"),
                      tr("每一步都要用**当前的** x 计算速度，而不是一直用 x0",
                         "compute the velocity from the **current** x at every step, not from x0 every time"))
    ok, path = safe_call(name, fn, lambda x, t: -x, x0, 1000)
    if not ok:
        return False
    if not torch.allclose(path[-1], x0 * math.exp(-1), atol=1e-3):
        return report(name, False, tr("u = −x、1000 步时终点应非常接近解析解 x0·e^{−1}",
                                      "with u = −x and 1000 steps, the endpoint should be very close to the closed form x0·e^{−1}"))
    # Time-dependent field u = (t, 0): using the time at the start of each step, 4 steps give x0 + (0.375, 0)
    ok, path = safe_call(name, fn, lambda x, t: torch.stack([torch.full_like(x[:, 0], float(t)),
                                                           torch.zeros_like(x[:, 1])], dim=1), x0, 4)
    if not ok:
        return False
    got = float((path[-1] - x0)[:, 0].mean())
    if not math.isclose(got, 0.375, abs_tol=1e-5):
        hint = tr("第 i 步（i = 0, 1, …）的时间是 t_start + i·h", "the time of step i (i = 0, 1, …) is t_start + i·h")
        if math.isclose(got, 0.625, abs_tol=1e-5):
            hint = tr("你用了每一步**终点**的时间 t + h；欧拉法用起点的时间 t_start + i·h（第一步 t = 0）",
                      "you used the time at the **end** of each step, t + h; Euler's method uses the start time "
                      "t_start + i·h (t = 0 for the first step)")
        elif math.isclose(got, 0.5, abs_tol=1e-5):
            hint = tr("结果等于解析解 0.5，说明你用了更精确的格式（如中点法）；本周要求的是朴素欧拉法",
                      "the result equals the exact solution 0.5, so you used a more accurate scheme (such as the "
                      "midpoint method); this week asks for plain Euler")
        return report(name, False, tr(f"u = (t, 0)、4 步时 x 坐标应增加 0.375（欧拉法），实际 {got:.4f}",
                                      f"with u = (t, 0) and 4 steps, the x coordinate should increase by 0.375 "
                                      f"(Euler's method); got {got:.4f}"), hint)
    ok, path = safe_call(name, fn, lambda x, t: c.expand_as(x), x0, 5, 0.2, 0.7)
    if not ok:
        return False
    if not torch.allclose(path[-1], x0 + 0.5 * c, atol=1e-5):
        return report(name, False, tr("从 t_start=0.2 走到 t_end=0.7，常速度场的位移应是 0.5·u",
                                      "going from t_start=0.2 to t_end=0.7, the displacement under a constant field should be 0.5·u"),
                      tr("h = (t_end − t_start) / n_steps，时间从 t_start 开始",
                         "h = (t_end − t_start) / n_steps, and time starts at t_start"))
    return report(name, True)


# ---------- Linear interpolation and the conditional velocity target ----------
def interpolant(fn):
    """fn(x0, x1, t) -> x_t = (1 − t)·x0 + t·x1 (x0 is noise, x1 is data; t has shape (B, 1) and broadcasts)."""
    import torch

    name = tr("线性插值 interpolant", "Linear interpolation interpolant")
    torch.manual_seed(0)
    x0, x1 = torch.randn(64, 2), torch.randn(64, 2) * 3 + 5
    for tv in (0.0, 1.0):
        t = torch.full((64, 1), tv)
        ok, xt = safe_call(name, fn, x0, x1, t)
        if not ok:
            return False
        if not isinstance(xt, torch.Tensor) or tuple(xt.shape) != (64, 2):
            return report(name, False, tr(f"应返回与 x0 同形状 (64, 2) 的张量，实际 {getattr(xt, 'shape', xt)!r}",
                                          f"should return a tensor with the same shape as x0, (64, 2); got "
                                          f"{getattr(xt, 'shape', xt)!r}"))
        want = x0 if tv == 0.0 else x1
        if not torch.allclose(xt, want, atol=1e-6):
            hint = "x_t = (1 − t)·x0 + t·x1"
            if torch.allclose(xt, x1 if tv == 0.0 else x0, atol=1e-6):
                hint = tr("时间方向反了：本课程（MIT 讲义）约定 t = 0 是噪声 x0、t = 1 是数据 x1",
                          "the time direction is reversed: this course (following the MIT lecture notes) uses "
                          "t = 0 for the noise x0 and t = 1 for the data x1")
            return report(name, False, tr(f"t = {tv:g} 时 x_t 应等于 {'噪声 x0' if tv == 0 else '数据 x1'}",
                                          f"at t = {tv:g}, x_t should equal {'the noise x0' if tv == 0 else 'the data x1'}"), hint)
    t = torch.rand(64, 1)
    ok, xt = safe_call(name, fn, x0, x1, t)
    if not ok:
        return False
    if not torch.allclose(xt, (1 - t) * x0 + t * x1, atol=1e-5):
        return report(name, False, tr("中间时刻的插值不对", "the interpolation at intermediate times is wrong"),
                      tr("每一行用自己的 t：t 的形状 (B, 1) 会自动广播到 (B, 2)",
                         "each row uses its own t: a t of shape (B, 1) broadcasts to (B, 2) automatically"))
    return report(name, True)


def fm_target(fn):
    """fn(x0, x1) -> the conditional velocity target x1 − x0 (the velocity along the straight line from the noise x0 to the data x1; independent of t)."""
    import torch

    name = tr("条件速度目标 fm_target", "Conditional velocity target fm_target")
    torch.manual_seed(0)
    x0, x1 = torch.randn(64, 2), torch.randn(64, 2) * 3 + 5
    ok, u = safe_call(name, fn, x0, x1)
    if not ok:
        return False
    if not isinstance(u, torch.Tensor) or tuple(u.shape) != (64, 2):
        return report(name, False, tr(f"应返回 (64, 2) 的张量，实际 {getattr(u, 'shape', u)!r}",
                                      f"should return a (64, 2) tensor; got {getattr(u, 'shape', u)!r}"))
    if torch.allclose(u, x0 - x1, atol=1e-6):
        return report(name, False, tr("符号反了：粒子从噪声 x0 走向数据 x1，速度是 x1 − x0",
                                      "the sign is flipped: particles move from the noise x0 to the data x1, so the velocity is x1 − x0"))
    return report(name, torch.allclose(u, x1 - x0, atol=1e-6), tr("目标应是 x1 − x0", "the target should be x1 − x0"),
                  tr("x_t = (1 − t)·x0 + t·x1 对 t 求导，就是 x1 − x0",
                     "differentiate x_t = (1 − t)·x0 + t·x1 with respect to t and you get x1 − x0"))


# ---------- Flow Matching loss ----------
class _Spy:
    """Records the (x, t) it was called with and outputs all zeros (with a gradient)."""

    def __init__(self):
        import torch
        self.w = torch.zeros((), requires_grad=True)
        self.calls = []

    def __call__(self, x, t):
        self.calls.append((x.detach().clone(), t.detach().clone() if hasattr(t, "detach") else t))
        return x * 0 + self.w


def fm_loss(fn):
    """fn(model, x1) -> scalar loss: internally samples noise x0 and t ~ U(0, 1) (shape (B, 1)), interpolates
    to get x_t, and returns mean((model(x_t, t) − (x1 − x0))²).

    Checks (1) (closed form): when the data is a single point c, the optimal velocity field is
    u*(x, t) = (c − x)/(1 − t), and the loss should be ≈ 0; (2) the loss of an all-zero model is
    ≈ mean(x1²) + 1; (3) the shape and distribution of t; (4) fresh noise on every call; (5) differentiable."""
    import torch

    name = tr("Flow Matching 损失 fm_loss", "Flow Matching loss fm_loss")
    torch.manual_seed(0)
    B = 20000
    c = torch.tensor([2.0, -1.0])
    x1 = c.repeat(B, 1)

    def oracle(x, t):
        return (c - x) / (1 - t)

    spy = _Spy()
    ok, loss = safe_call(name, fn, spy, x1)
    if not ok:
        return False
    if not spy.calls:
        return report(name, False, tr("fm_loss 没有调用 model(x_t, t)", "fm_loss never called model(x_t, t)"))
    _, t_seen = spy.calls[-1]
    if not isinstance(t_seen, torch.Tensor) or t_seen.numel() != B:
        return report(name, False, tr(f"传给模型的 t 应是每个样本一个的张量（{B} 个数），实际 "
                                      f"{getattr(t_seen, 'shape', t_seen)!r}",
                                      f"the t passed to the model should be a tensor with one value per sample "
                                      f"({B} numbers); got {getattr(t_seen, 'shape', t_seen)!r}"), "t = torch.rand(B, 1)")
    if tuple(t_seen.shape) != (B, 1):
        return report(name, False, tr(f"2D 数据上 t 的形状应是 (B, 1)，实际 {tuple(t_seen.shape)}",
                                      f"on 2D data, t should have shape (B, 1); got {tuple(t_seen.shape)}"),
                      tr("(B, 1) 才能和 (B, 2) 的 x0、x1 广播相乘；写成 torch.rand(B, 1)",
                         "only (B, 1) broadcasts against the (B, 2) x0 and x1; write torch.rand(B, 1)"))
    tm, tv = float(t_seen.mean()), float(t_seen.var())
    if not (t_seen.min() >= 0 and t_seen.max() <= 1 and abs(tm - 0.5) < 0.02 and abs(tv - 1 / 12) < 0.01):
        return report(name, False, tr(f"t 应服从 [0, 1] 上的均匀分布（均值 0.5、方差 1/12），实际均值 {tm:.3f}、方差 {tv:.4f}",
                                      f"t should be uniform on [0, 1] (mean 0.5, variance 1/12); got mean {tm:.3f}, "
                                      f"variance {tv:.4f}"),
                      tr("用 torch.rand（均匀分布），不是 torch.randn（正态分布）",
                         "use torch.rand (uniform), not torch.randn (normal)"))
    try:
        lv = float(loss.detach() if isinstance(loss, torch.Tensor) else loss)
    except (TypeError, ValueError, RuntimeError):
        return report(name, False, tr(f"应返回一个标量，实际形状 {getattr(loss, 'shape', None)}",
                                      f"should return a scalar; got shape {getattr(loss, 'shape', None)}"),
                      tr("最后 .mean()", "finish with .mean()"))
    expected_zero = float((c ** 2).mean()) + 1.0
    if not math.isclose(lv, expected_zero, rel_tol=0.05):
        hint = tr("损失 = ((model(x_t, t) − target) ** 2).mean()——对所有元素取平均",
                  "loss = ((model(x_t, t) − target) ** 2).mean(), averaged over all elements")
        if lv > 100 * expected_zero:
            hint = tr("数值太大：你可能用了 .sum()；课程统一用 .mean()",
                      "the value is far too large: you probably used .sum(); the course always uses .mean()")
        elif math.isclose(lv, expected_zero / 3, rel_tol=0.05):
            # Target written as x1 − x_t = (1 − t)(x1 − x0) (or x_t − x0 = t(x1 − x0)): the all-zero model's loss is ≈ E[(1 − t)²] = 1/3 as large
            hint = tr("目标写错了：应是 x1 − x0（与 t 无关），不是 x1 − x_t。x1 − x_t = (1 − t)·(x1 − x0)，"
                      "所以全零模型的损失只有正确值的约 1/3",
                      "the target is wrong: it should be x1 − x0 (independent of t), not x1 − x_t. "
                      "x1 − x_t = (1 − t)·(x1 − x0), so the all-zero model's loss is only about 1/3 of the correct value")
        return report(name, False, tr(f"全零模型的损失应 ≈ mean(x1²) + 1 = {expected_zero:.2f}，实际 {lv:.3f}",
                                      f"the all-zero model's loss should be ≈ mean(x1²) + 1 = {expected_zero:.2f}; "
                                      f"got {lv:.3f}"), hint)
    ok, loss2 = safe_call(name, fn, spy, x1)
    if not ok:
        return False
    if float(loss2.detach() if isinstance(loss2, torch.Tensor) else loss2) == lv:
        return report(name, False, tr("两次调用的损失完全相同：每次都应重新采样噪声 x0 与 t",
                                      "two calls gave exactly the same loss: resample the noise x0 and t on every call"),
                      tr("x0 = torch.randn_like(x1)、t = torch.rand(B, 1) 写在函数里面",
                         "put x0 = torch.randn_like(x1) and t = torch.rand(B, 1) inside the function"))
    if not (isinstance(loss, torch.Tensor) and loss.requires_grad):
        return report(name, False, tr("损失不能对模型参数求导", "the loss can't be differentiated with respect to the model parameters"),
                      tr("返回 torch 张量；不要 .item() 或转成 numpy",
                         "return a torch tensor; don't call .item() or convert to numpy"))
    loss.backward()
    if spy.w.grad is None:
        return report(name, False, tr("损失不能对模型参数求导", "the loss can't be differentiated with respect to the model parameters"),
                      tr("不要 .item() 或转成 numpy；保持 torch 运算",
                         "don't call .item() or convert to numpy; keep everything in torch operations"))
    ok, loss_o = safe_call(name, fn, oracle, x1)
    if not ok:
        return False
    if not float(loss_o) < 1e-3:
        return report(name, False, tr(f"数据只有一个点 c 时，最优速度场 (c − x)/(1 − t) 的损失应 ≈ 0，实际 {float(loss_o):.4f}",
                                      f"when the data is a single point c, the optimal velocity field (c − x)/(1 − t) "
                                      f"should have loss ≈ 0; got {float(loss_o):.4f}"),
                      tr("插值与目标要配套：x_t = (1 − t)·x0 + t·x1，目标 x1 − x0；t = 0 是噪声。"
                         "检查是否把 x0、x1 的位置写反了，或者模型收到的不是 x_t",
                         "the interpolation and the target must match: x_t = (1 − t)·x0 + t·x1, target x1 − x0; "
                         "t = 0 is noise. Check whether you swapped x0 and x1, or whether the model receives "
                         "something other than x_t"))
    return report(name, True)


def train_step(fn):
    """fn(model, optimizer, x1) -> the loss of this step (a float): zero the gradients → fm_loss → backpropagate → update.

    Runs 300 steps with a fresh small MLP on the two-Gaussian data and checks that the loss drops
    clearly and that the parameters really get updated."""
    import torch
    from torch import nn

    name = tr("训练一步 train_step", "One training step train_step")

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))

        def forward(self, x, t):
            t = torch.as_tensor(t, dtype=x.dtype).reshape(-1, 1).expand(len(x), 1)
            return self.net(torch.cat([x, t], dim=1))

    torch.manual_seed(0)
    model = _MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()]
    means = torch.tensor([[-3.0, 0.0], [3.0, 0.0]])
    losses = []
    for _ in range(300):
        x1 = means[torch.randint(0, 2, (256,))] + 0.7 * torch.randn(256, 2)
        ok, loss = safe_call(name, fn, model, opt, x1)
        if not ok:
            return False
        try:
            losses.append(float(loss))
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回这一步的损失（一个数），实际 {loss!r}",
                                          f"should return this step's loss (a number); got {loss!r}"), "return loss.item()")
    if all(torch.equal(a, p.detach()) for a, p in zip(before, model.parameters())):
        return report(name, False, tr("300 步之后参数一点没变", "the parameters haven't changed at all after 300 steps"),
                      tr("五步核心：optimizer.zero_grad() → loss → loss.backward() → optimizer.step()",
                         "the core steps: optimizer.zero_grad() → loss → loss.backward() → optimizer.step()"))
    first, last = float(np.mean(losses[:30])), float(np.mean(losses[-30:]))
    if not np.isfinite(last):
        return report(name, False, tr("损失变成了 NaN/inf", "the loss became NaN/inf"),
                      tr("检查学习率与损失的写法", "check the learning rate and how the loss is written"))
    return report(name, last < 0.75 * first,
                  tr(f"损失应明显下降：前 30 步平均 {first:.3f}，后 30 步平均 {last:.3f}",
                     f"the loss should drop clearly: mean of the first 30 steps {first:.3f}, of the last 30 steps {last:.3f}"),
                  tr("确认每一步都调用了 optimizer.zero_grad()（否则梯度累加），且 fm_loss 用的是传进来的 model",
                     "make sure every step calls optimizer.zero_grad() (otherwise gradients accumulate), and that "
                     "fm_loss uses the model that was passed in"))


# ---------- Homework: structure and trend of the steps × seeds results ----------
def steps_trend(results):
    """Expected structure: results[dataset name][Euler steps] = {"ed": [3 seeds], "precision": [3 seeds]},
    with steps exactly {2, 5, 20, 100} and at least one dataset. Checks the structure, and checks that on
    every dataset 100 steps beat 2 steps (smaller energy distance, larger precision)."""
    name = tr("欧拉步数实验的结果与趋势", "Results and trend of the Euler-steps experiment")
    if not isinstance(results, dict) or not results:
        return report(name, False, tr(f"results 应是非空 dict（键 = 数据集名），实际 {type(results).__name__}",
                                      f"results should be a non-empty dict (keys = dataset names); got {type(results).__name__}"))
    for ds, by_steps in results.items():
        if not isinstance(by_steps, dict):
            return report(name, False, tr(f"results[{ds!r}] 应是 {{步数: {{'ed': [...], 'precision': [...]}}}}",
                                          f"results[{ds!r}] should be {{steps: {{'ed': [...], 'precision': [...]}}}}"))
        try:
            got = sorted(int(k) for k in by_steps)
        except (TypeError, ValueError):
            return report(name, False, tr(f"results[{ds!r}] 的键应是欧拉步数（整数），实际 {list(by_steps)!r}",
                                          f"the keys of results[{ds!r}] should be Euler step counts (integers); "
                                          f"got {list(by_steps)!r}"))
        if got != sorted(STEPS):
            return report(name, False, tr(f"results[{ds!r}] 应恰好包含步数 {STEPS}，实际 {got}",
                                          f"results[{ds!r}] should contain exactly the step counts {STEPS}; got {got}"))
        stats = {}
        for k, v in by_steps.items():
            if not isinstance(v, dict) or not {"ed", "precision"} <= set(v):
                return report(name, False, tr(f"results[{ds!r}][{k}] 应是含 'ed' 与 'precision' 两个列表的 dict",
                                              f"results[{ds!r}][{k}] should be a dict with two lists, 'ed' and 'precision'"))
            for key in ("ed", "precision"):
                vals = [float(x) for x in v[key]]
                if len(vals) != N_SEEDS:
                    return report(name, False, tr(f"results[{ds!r}][{k}]['{key}'] 应有 {N_SEEDS} 个种子的结果，实际 {len(vals)} 个",
                                                  f"results[{ds!r}][{k}]['{key}'] should have results for {N_SEEDS} "
                                                  f"seeds; got {len(vals)}"),
                                  tr("同一配置跑 seed 0/1/2 三次——2 步时种子间方差很大，少于 3 个种子无法报告均值 ± 标准差",
                                     "run the same configuration three times with seeds 0/1/2: at 2 steps the "
                                     "variance across seeds is large, and with fewer than 3 seeds you can't report "
                                     "mean ± standard deviation"))
                if not all(np.isfinite(vals)):
                    return report(name, False, tr(f"results[{ds!r}][{k}]['{key}'] 里有非有限数：{vals}",
                                                  f"results[{ds!r}][{k}]['{key}'] contains non-finite values: {vals}"))
            if not all(0.0 <= float(p) <= 1.0 for p in v["precision"]):
                return report(name, False, tr(f"results[{ds!r}][{k}]['precision'] 应在 [0, 1] 内：{list(v['precision'])}",
                                              f"results[{ds!r}][{k}]['precision'] should be within [0, 1]: "
                                              f"{list(v['precision'])}"))
            stats[int(k)] = (float(np.mean(v["ed"])), float(np.mean(v["precision"])))
        if not stats[100][0] < stats[2][0]:
            return report(name, False, tr(f"{ds}：100 步的能量距离（{stats[100][0]:.4f}）应小于 2 步（{stats[2][0]:.4f}）",
                                          f"{ds}: the energy distance at 100 steps ({stats[100][0]:.4f}) should be "
                                          f"smaller than at 2 steps ({stats[2][0]:.4f})"),
                          tr("检查欧拉采样：步长 1/n_steps、时间从 0（噪声）走到 1（数据）；不同步数要用同一个训练好的模型",
                             "check the Euler sampler: step size 1/n_steps, time going from 0 (noise) to 1 (data); "
                             "use the same trained model for every step count"))
        if not stats[100][1] > stats[2][1]:
            return report(name, False, tr(f"{ds}：100 步的 precision（{stats[100][1]:.3f}）应大于 2 步（{stats[2][1]:.3f}）",
                                          f"{ds}: the precision at 100 steps ({stats[100][1]:.3f}) should be larger "
                                          f"than at 2 steps ({stats[2][1]:.3f})"),
                          tr("knn_precision(样本, 真实参考样本)：第一个参数是生成样本",
                             "knn_precision(samples, real reference samples): the first argument is the generated samples"))
    return report(name, True)


def energy_distance_value(d):
    """Energy distance on the moons data: MLP 3→128→128→2, 3000 steps of Flow Matching, 100 Euler steps, 2000 samples."""
    return _in_range(tr("月牙：欧拉 100 步样本的能量距离", "Moons: energy distance of samples from 100 Euler steps"),
                     d, -0.01, 0.04,
                     tr("本机实测 0.004–0.02（真 vs 真的噪声地板约 0 ± 0.003）。明显偏大：检查采样是否从 t=0 的"
                        "N(0, I) 噪声出发、是否走满 0→1、训练时插值与目标是否配套；"
                        "远小于 −0.01：检查是否把同一组样本和自己比较",
                        "measured 0.004–0.02 on our machine (the real-vs-real noise floor is about 0 ± 0.003). "
                        "Clearly too large: check that sampling starts from N(0, I) noise at t=0, runs all the way "
                        "from 0 to 1, and that the interpolation and the target match during training. "
                        "Far below −0.01: check whether you compared a set of samples with itself"))


def mnist_samples_shape(x):
    """Generated samples from MNIST Flow Matching: a finite (N, 1, 14, 14) or (N, 1, 28, 28) tensor, pixels roughly
    in [−1, 1], overall mean close to real MNIST (mostly −1 background, mean about −0.7)."""
    import torch

    name = tr("MNIST 生成样本", "Generated MNIST samples")
    if not isinstance(x, torch.Tensor):
        return report(name, False, tr(f"应传入 torch 张量，实际 {type(x).__name__}",
                                      f"expected a torch tensor, got {type(x).__name__}"))
    if x.dim() != 4 or x.shape[1] != 1 or tuple(x.shape[2:]) not in ((14, 14), (28, 28)):
        return report(name, False, tr(f"形状应是 (N, 1, 14, 14) 或 (N, 1, 28, 28)，实际 {tuple(x.shape)}",
                                      f"the shape should be (N, 1, 14, 14) or (N, 1, 28, 28); got {tuple(x.shape)}"))
    if not torch.isfinite(x).all():
        return report(name, False, tr("样本里有 NaN/inf", "the samples contain NaN/inf"),
                      tr("采样时是否在 torch.no_grad() 下、模型是否 eval()、步长是否 1/n_steps",
                         "check that sampling runs under torch.no_grad(), the model is in eval(), and the step size is 1/n_steps"))
    m = float(x.float().mean())
    if m > -0.35:
        return report(name, False, tr(f"样本均值 {m:.3f} 太高（真实数据约 −0.7，纯噪声约 0）——看起来还接近噪声",
                                      f"the sample mean {m:.3f} is too high (real data is about −0.7, pure noise "
                                      f"about 0), so the samples still look close to noise"),
                      tr("检查欧拉采样是否走满 t 从 0 到 1、训练步数是否足够、数据是否缩放到 [−1, 1]",
                         "check that Euler sampling runs t all the way from 0 to 1, that you trained for enough "
                         "steps, and that the data is scaled to [−1, 1]"))
    frac_out = float((x.abs() > 1.5).float().mean())
    return report(name, frac_out < 0.05, tr(f"有 {frac_out:.1%} 的像素绝对值 > 1.5，远超数据范围 [−1, 1]",
                                            f"{frac_out:.1%} of the pixels have absolute value > 1.5, far outside "
                                            f"the data range [−1, 1]"),
                  tr("训练数据要先缩放到 [−1, 1]（generative.load_mnist 已经做了）；采样步长过大也会冲出范围",
                     "the training data must first be scaled to [−1, 1] (generative.load_mnist already does this); "
                     "too large a sampling step can also overshoot the range"))
