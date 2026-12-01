"""Week 8 self-checks. Usage: from zero2researcher.checks import week08 as ck; ck.mnist_mlp_accuracy(acc)

For function exercises, pass the function itself (no parentheses), e.g. ck.train_loop(train_one_epoch, evaluate);
for everything else, pass the number you computed. Results that involve randomness are checked against a sensible range.
torch is imported only inside the functions, so this module can be imported without torch installed.
"""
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
        return report(name, False, tr(f"数值不是有限数（{v}），训练大概率发散了",
                                      f"the value is not finite ({v}); training most likely diverged"), hint)
    return report(name, lo <= v <= hi,
                  tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}", f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


# ---------- exercises ----------
def tensor_shapes(a, b, c):
    """E1: the reshape, transpose, and broadcasting trio."""
    import torch
    name = tr("tensor 形状操练", "Tensor shape drill")
    for label, t in [("a", a), ("b", b), ("c", c)]:
        if not isinstance(t, torch.Tensor):
            return report(name, False, tr(f"{label} 应是 torch.Tensor，实际是 {type(t).__name__}",
                                          f"{label} should be a torch.Tensor, got {type(t).__name__}"))
    exp_a = torch.arange(12).reshape(3, 4)
    if a.shape != (3, 4) or not torch.equal(a.reshape(3, 4), exp_a):
        return report(name, False, tr(f"a 应是 0..11 组成的 3×4 tensor，实际 shape {tuple(a.shape)}",
                                      f"a should be a 3×4 tensor holding 0..11, got shape {tuple(a.shape)}"),
                      "torch.arange(12).reshape(3, 4)")
    if b.shape != (4, 3) or not torch.equal(b, exp_a.T):
        return report(name, False, tr(f"b 应是 a 的转置（shape (4, 3)），实际 shape {tuple(b.shape)}",
                                      f"b should be the transpose of a (shape (4, 3)), got shape {tuple(b.shape)}"),
                      tr("a.T 或 a.permute(1, 0)", "a.T or a.permute(1, 0)"))
    exp_c = torch.arange(3).reshape(3, 1) * 10 + torch.arange(4)
    if c.shape != (3, 4) or not torch.equal(c, exp_c):
        return report(name, False, tr(f"c 应满足 c[i, j] = 10*i + j（shape (3, 4)），实际 shape {tuple(c.shape)}",
                                      f"c should satisfy c[i, j] = 10*i + j (shape (3, 4)), got shape {tuple(c.shape)}"),
                      tr("列向量 (3,1) 和行向量 (4,) 相加/相乘时会自动广播成 (3,4)",
                         "adding/multiplying a column vector (3,1) and a row vector (4,) broadcasts to (3,4) automatically"))
    return report(name, True)


def numpy_roundtrip(t, back):
    """E2: NumPy array -> tensor -> NumPy array."""
    import torch
    name = tr("NumPy ↔ tensor 往返", "NumPy ↔ tensor round trip")
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    if not isinstance(t, torch.Tensor):
        return report(name, False, tr(f"t 应是 torch.Tensor，实际是 {type(t).__name__}",
                                      f"t should be a torch.Tensor, got {type(t).__name__}"),
                      tr("torch.from_numpy(arr) 或 torch.tensor(arr)", "torch.from_numpy(arr) or torch.tensor(arr)"))
    if tuple(t.shape) != (2, 3) or not np.allclose(t.detach().cpu().numpy(), arr):
        return report(name, False, tr("t 的 shape 或数值与原数组不一致",
                                      "the shape or values of t differ from the original array"))
    if not isinstance(back, np.ndarray):
        return report(name, False, tr(f"back 应是 np.ndarray，实际是 {type(back).__name__}",
                                      f"back should be an np.ndarray, got {type(back).__name__}"), "t.numpy()")
    if back.shape != (2, 3) or not np.allclose(back, arr):
        return report(name, False, tr("back 的 shape 或数值与原数组不一致",
                                      "the shape or values of back differ from the original array"))
    return report(name, True)


def five_step_order(order):
    """E3: ordering the five steps of the training loop (A backward, B step, C forward, D zero_grad, E loss).

    Rule: C before E, E before A, A before B, and D not between A and B.
    So all four correct orders are accepted: DCEAB (zeroing first), CDEAB, CEDAB (the one this course teaches),
    CEABD (the official Quickstart / Optimization tutorials: zero after step, so the gradients are already 0 before
    the next backward)."""
    name = tr("训练循环五步排序", "Ordering the five training-loop steps")
    try:
        got = [str(x).strip().upper() for x in order]
    except TypeError:
        return report(name, False, tr(f"应传入 5 个字母组成的列表，实际是 {type(order).__name__}",
                                      f"expected a list of 5 letters, got {type(order).__name__}"))
    if sorted(got) != ["A", "B", "C", "D", "E"]:
        return report(name, False, tr(f"应恰好包含 A–E 各一次，实际 {got}",
                                      f"should contain each of A–E exactly once, got {got}"))
    pos = {s: i for i, s in enumerate(got)}
    if not pos["C"] < pos["E"] < pos["A"] < pos["B"]:
        return report(name, False, tr(f"顺序 {got} 不对", f"the order {got} is wrong"),
                      tr("前向 → 损失 → 反向 → 更新 这四步的先后是固定的："
                         "没有前向就算不出损失，没有损失就没法反向，没有梯度就没法更新",
                         "the order forward → loss → backward → update is fixed: without a forward pass there is "
                         "no loss, without a loss there is no backward pass, and without gradients there is no update"))
    return report(name, not (pos["A"] < pos["D"] < pos["B"]),
                  tr(f"顺序 {got} 不对", f"the order {got} is wrong"),
                  tr("zero_grad 夹在 backward 和 step 之间，会把刚算好的梯度清零，step 就什么也没更新。"
                     "想一想：清零只要发生在下一次 backward 之前就行，它可以放在哪几个位置？",
                     "zero_grad between backward and step wipes out the gradients you just computed, so step "
                     "updates nothing. Think about it: zeroing only has to happen before the next backward. "
                     "Which positions does that leave?"))


def mse_grad_agreement(rel_err):
    return _in_range(tr("autograd 与手推 MSE 梯度的相对误差",
                        "Relative error between autograd and the hand-derived MSE gradient"), rel_err, 0.0, 1e-5,
                     tr("rel_err = |w.grad - 手推梯度| / max(|手推梯度|, 1e-12)；"
                        "注意用 float64（torch.tensor(x_data) 对 float64 的 NumPy 数组默认就是 float64）",
                        "rel_err = |w.grad - hand-derived gradient| / max(|hand-derived gradient|, 1e-12); "
                        "use float64 (torch.tensor(x_data) on a float64 NumPy array is float64 by default)"))


# ---------- homework: the training loop ----------
def train_loop(train_fn, eval_fn):
    """Verify train_one_epoch / evaluate on small synthetic data:
    the loss goes down, evaluate's accuracy is correct, evaluate doesn't change parameters, and no_grad and
    eval mode are used."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    name = tr("训练循环 train_one_epoch / evaluate", "Training loop train_one_epoch / evaluate")

    class _Probe(nn.Module):
        """Records (gradients enabled?, training mode?) at every forward pass."""

        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.lin = nn.Linear(2, 2)
            self.records = []

        def forward(self, x):
            self.records.append((torch.is_grad_enabled(), self.training))
            return self.lin(x)

    g = torch.Generator().manual_seed(0)
    X = torch.randn(256, 2, generator=g)
    y = (X[:, 0] + X[:, 1] > 0).long()
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=False)
    device = torch.device("cpu")
    model = _Probe()
    criterion = nn.CrossEntropyLoss()

    # 0) Run one pass with a probe optimizer that doesn't update the parameters, snapshotting the gradients at every
    #    step, to tell whether they were zeroed before backward (optimizer.zero_grad() or model.zero_grad() both work).
    probe_opt = torch.optim.SGD(model.parameters(), lr=0.0)
    snaps = []
    _orig_step = probe_opt.step

    def _recording_step(closure=None):
        grad = model.lin.weight.grad
        snaps.append(None if grad is None else grad.detach().clone())
        return _orig_step(closure)

    probe_opt.step = _recording_step
    ok, first = safe_call(name, train_fn, model, loader, criterion, probe_opt, device)
    if not ok:
        return False
    if len(snaps) >= 2 and snaps[0] is not None and snaps[1] is not None:
        # Reference gradients: the parameters haven't moved (lr=0); compute the "clean" gradient of each of the first two batches
        batches = list(loader)
        refs = []
        for xb, yb in batches[:2]:
            model.zero_grad()
            criterion(model.lin(xb), yb).backward()
            refs.append(model.lin.weight.grad.detach().clone())
        model.zero_grad()
        if not torch.allclose(snaps[1], refs[1], atol=1e-5):
            if torch.allclose(snaps[1], refs[0] + refs[1], atol=1e-5):
                return report(name, False, tr("第二个 batch 的梯度是前两个 batch 之和——梯度在跨 batch 累加",
                                              "the gradient of the second batch is the sum of the first two batches: "
                                              "gradients are accumulating across batches"),
                              tr("loss.backward() 之前要 optimizer.zero_grad()（.grad 是累加的，这正是 micrograd 教的）",
                                 "call optimizer.zero_grad() before loss.backward() (.grad accumulates, which is "
                                 "exactly what micrograd taught you)"))
            return report(name, False, tr("step 时的梯度与该 batch 应有的梯度不一致",
                                          "the gradient at step time differs from what this batch should give"),
                          tr("每个 batch 都要：前向 → 损失 → zero_grad → backward → step",
                             "every batch needs: forward → loss → zero_grad → backward → step"))

    # 1) train_one_epoch returns a float, and the loss goes down over several epochs
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    if not isinstance(first, float):
        return report(name, False, tr(f"train_one_epoch 应返回 float 平均损失，实际 {type(first).__name__}",
                                      f"train_one_epoch should return the mean loss as a float, got {type(first).__name__}"),
                      tr("criterion 返回的是这个 batch 的平均损失：按 batch 大小加权累加，最后除以样本总数，返回 Python float",
                         "criterion returns the mean loss of the batch: accumulate it weighted by batch size, divide "
                         "by the total number of samples at the end, and return a Python float"))
    losses = [first]
    for _ in range(4):
        losses.append(train_fn(model, loader, criterion, optimizer, device))
    if not (np.isfinite(losses[-1]) and losses[-1] < losses[0]):
        return report(name, False,
                      tr(f"训练 5 个 epoch 后损失应明显下降，实际 {losses[0]:.4f} → {losses[-1]:.4f}",
                         f"the loss should drop clearly after 5 epochs of training, got {losses[0]:.4f} → {losses[-1]:.4f}"),
                      tr("检查五步的顺序，尤其是 optimizer.zero_grad() 是否在 loss.backward() 之前",
                         "check the order of the five steps, especially that optimizer.zero_grad() comes before "
                         "loss.backward()"))
    # Reference accuracy (the model is trained by now; on linearly separable data it should be >= 0.9)
    with torch.no_grad():
        ref_acc = (model.lin(X).argmax(dim=1) == y).float().mean().item()
    # 2) evaluate: returns the correct accuracy
    model.records.clear()
    before = [p.detach().clone() for p in model.parameters()]
    ok, acc = safe_call(name, eval_fn, model, loader, device)
    if not ok:
        return False
    if not isinstance(acc, float) or not (0.0 <= acc <= 1.0):
        return report(name, False, tr(f"evaluate 应返回 0–1 之间的 float 准确率，实际 {acc!r}",
                                      f"evaluate should return the accuracy as a float between 0 and 1, got {acc!r}"))
    if abs(acc - ref_acc) > 1e-6:
        return report(name, False, tr(f"evaluate 的准确率不对：期望 {ref_acc:.4f}，实际 {acc:.4f}",
                                      f"evaluate's accuracy is wrong: expected {ref_acc:.4f}, got {acc:.4f}"),
                      tr("预测类别 = logits 在类别维（dim=1）上最大的那一个；数出与标签相等的个数，最后除以样本总数",
                         "predicted class = the largest logit along the class dimension (dim=1); count how many "
                         "equal the labels, then divide by the total number of samples"))
    # 3) evaluate must not change the parameters
    after = list(model.parameters())
    if not all(torch.equal(b, a.detach()) for b, a in zip(before, after)):
        return report(name, False, tr("evaluate 改动了模型参数——评估阶段绝不能更新模型",
                                      "evaluate changed the model's parameters: evaluation must never update the model"),
                      tr("evaluate 里不应出现 optimizer 或 backward", "evaluate should not contain optimizer or backward"))
    # 4) during evaluate, gradients must be off and the model in eval mode
    if any(grad_on for grad_on, _ in model.records):
        return report(name, False, tr("evaluate 的前向没有关闭梯度",
                                      "gradients were not turned off in evaluate's forward pass"),
                      tr("把整个评估循环放进 with torch.no_grad(): 里",
                         "put the whole evaluation loop inside with torch.no_grad():"))
    if any(training for _, training in model.records):
        return report(name, False, tr("evaluate 期间模型仍处于训练模式",
                                      "the model was still in training mode during evaluate"),
                      tr("evaluate 开头调用 model.eval()", "call model.eval() at the start of evaluate"))
    # 5) when training resumes after evaluate, train_one_epoch must switch the model back to training mode
    model.records.clear()
    train_fn(model, loader, criterion, optimizer, device)
    if not any(training for _, training in model.records):
        return report(name, False, tr("evaluate 之后再训练时模型没有回到训练模式",
                                      "when training resumed after evaluate, the model did not go back to training mode"),
                      tr("train_one_epoch 开头调用 model.train()", "call model.train() at the start of train_one_epoch"))
    return report(name, True)


# ---------- homework: three-way MNIST comparison (10k training subset; ranges = dev-machine results ± margin) ----------
def mnist_mlp_accuracy(acc):
    return _in_range(tr("MNIST MLP 测试准确率", "MNIST MLP test accuracy"), acc, 0.93, 0.97,
                     tr("MLP 784-256-10、Adam lr=1e-3、3 epochs、batch 64、"
                        "Normalize((0.1307,), (0.3081,))，训练用固定的前 1 万张",
                        "MLP 784-256-10, Adam lr=1e-3, 3 epochs, batch 64, "
                        "Normalize((0.1307,), (0.3081,)), trained on the fixed first 10,000 images"))


def mnist_lr_accuracy(acc):
    return _in_range(tr("MNIST 逻辑回归测试准确率", "MNIST logistic regression test accuracy"), acc, 0.88, 0.93,
                     tr("LogisticRegression(max_iter=1000)，输入为展平像素 / 255，"
                        "训练子集与 MLP 完全相同",
                        "LogisticRegression(max_iter=1000) on flattened pixels / 255, "
                        "with exactly the same training subset as the MLP"))


def mnist_rf_accuracy(acc):
    return _in_range(tr("MNIST 随机森林测试准确率", "MNIST random forest test accuracy"), acc, 0.93, 0.97,
                     tr("RandomForestClassifier(n_estimators=100)，输入为展平像素，"
                        "训练子集与 MLP 完全相同",
                        "RandomForestClassifier(n_estimators=100) on flattened pixels, "
                        "with exactly the same training subset as the MLP"))
