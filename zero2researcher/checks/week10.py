"""Week 10 self-checks. Usage: from zero2researcher.checks import week10 as ck; ck.conv_output_size(conv_output_size)

For function exercises, pass the function itself (no parentheses), e.g. ck.conv2d_numpy(conv2d_numpy);
model checks accept either the class itself or an instance, e.g. ck.textcnn_shapes(TextCNN);
the remaining checks take the numbers you computed. Results that depend on training randomness are
checked against a reasonable range (local measurements plus a margin).
torch is imported only inside functions, so this module can be imported without torch installed.
"""
import math

import numpy as np

from .. import tr
from . import report, safe_call

KERNEL_WIDTHS = (2, 3, 5, 7)
N_SEEDS = 3
BOARD_COLUMNS = ("model", "test_acc", "week")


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


# ---------- Reference implementations ----------
def _conv_out(W, K, P=0, S=1):
    """Output size of a convolution / pooling: floor((W - K + 2P) / S) + 1."""
    return (W - K + 2 * P) // S + 1


def _ref_conv2d(img, kernel):
    """Valid, stride-1 2D cross-correlation (same convention as torch.nn.functional.conv2d: the kernel is not flipped)."""
    img, kernel = np.asarray(img, dtype=float), np.asarray(kernel, dtype=float)
    kh, kw = kernel.shape
    oh, ow = img.shape[0] - kh + 1, img.shape[1] - kw + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = (img[i:i + kh, j:j + kw] * kernel).sum()
    return out


def _exercise_cnn():
    """The small CNN from exercise E3 (MNIST-sized input 1x28x28)."""
    from torch import nn
    return nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 5 * 5, 10),
    )


def _ref_param_count():
    return sum(p.numel() for p in _exercise_cnn().parameters())


# ---------- Exercises: convolution arithmetic ----------
def conv_output_size(fn):
    """The learner's conv_output_size(W, K, P, S): compared with the formula on several (W, K, P, S)."""
    name = tr("卷积输出尺寸 conv_output_size", "convolution output size: conv_output_size")
    cases = [
        (28, 3, 0, 1),    # MNIST, 3x3, valid -> 26
        (28, 3, 1, 1),    # padding 1 keeps the size -> 28
        (32, 5, 0, 1),    # first layer of the blitz net -> 28
        (32, 5, 2, 1),    # padding 2 keeps the size -> 32
        (28, 2, 0, 2),    # 2x2 pooling, stride 2 -> 14
        (7, 3, 0, 2),     # stride 2 -> 3
        (8, 3, 0, 2),     # doesn't divide evenly: round down -> 3
        (32, 3, 1, 2),    # stride 2 + padding 1 -> 16
        (256, 5, 0, 1),   # text Conv1d, L=256, k=5 -> 252
    ]
    for W, K, P, S in cases:
        ok, got = safe_call(name, fn, W, K, P, S)
        if not ok:
            return False
        exp = _conv_out(W, K, P, S)
        if isinstance(got, float) and not float(got).is_integer():
            return report(name, False, tr(f"W={W}, K={K}, P={P}, S={S} 时返回了小数 {got}",
                                          f"for W={W}, K={K}, P={P}, S={S} it returned a fraction, {got}"),
                          tr("输出尺寸必须是整数：除不尽时向下取整，用整除 //",
                             "the output size must be an integer: when it doesn't divide evenly, round down with integer division //"))
        try:
            same = int(got) == exp
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个整数，实际是 {type(got).__name__}",
                                          f"should return an integer, got {type(got).__name__}"))
        if not same:
            return report(name, False, tr(f"W={W}, K={K}, P={P}, S={S} 时期望 {exp}，实际 {got}",
                                          f"for W={W}, K={K}, P={P}, S={S} expected {exp}, got {got}"),
                          tr("公式：(W − K + 2P) // S + 1——padding 两边都加，所以是 2P",
                             "formula: (W − K + 2P) // S + 1. Padding is added on both sides, hence 2P"))
    return report(name, True)


def conv2d_numpy(fn):
    """The learner's conv2d_numpy(img, kernel): compared element by element with torch.nn.functional.conv2d (tolerance 1e-6)."""
    import torch
    import torch.nn.functional as F

    name = tr("conv2d_numpy 与 F.conv2d 对照", "conv2d_numpy vs F.conv2d")
    rng = np.random.default_rng(10)
    cases = [
        (rng.normal(size=(6, 6)), rng.normal(size=(3, 3))),
        (rng.normal(size=(7, 5)), rng.normal(size=(2, 3))),     # non-square image and non-square kernel
        (rng.normal(size=(5, 5)), rng.normal(size=(5, 5))),     # kernel as large as the image -> 1x1
        (np.tile(np.arange(6.0), (6, 1)),                       # horizontal gradient image + Sobel Gx
         np.array([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])),
    ]
    for img, k in cases:
        ok, got = safe_call(name, fn, img.copy(), k.copy())
        if not ok:
            return False
        exp = F.conv2d(torch.tensor(img)[None, None], torch.tensor(k)[None, None])[0, 0].numpy()
        try:
            got = np.asarray(got, dtype=float)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回 NumPy 数组，实际是 {type(got).__name__}",
                                          f"should return a NumPy array, got {type(got).__name__}"))
        if got.shape != exp.shape:
            return report(name, False,
                          tr(f"图 {img.shape}、核 {k.shape} 时输出 shape 应为 {exp.shape}，实际 {got.shape}",
                             f"for image {img.shape} and kernel {k.shape} the output shape should be {exp.shape}, got {got.shape}"),
                          tr("valid 卷积：输出高 = H − kh + 1，宽 = W − kw + 1；"
                             "循环范围写成 range(H) 会越界或多出一圈",
                             "valid convolution: output height = H − kh + 1, width = W − kw + 1. "
                             "Looping over range(H) runs off the edge or adds an extra ring"))
        if not np.allclose(got, exp, atol=1e-6):
            flipped = _ref_conv2d(img, k[::-1, ::-1])
            if np.allclose(got, flipped, atol=1e-6):
                return report(name, False, tr("你的结果等于把核翻转 180° 之后的结果",
                                              "your result equals the result with the kernel rotated by 180°"),
                              tr("你实现的是数学教科书里的'真卷积'（先翻转核）。PyTorch 的 conv2d 实际做的是"
                                 "互相关：核不翻转，直接逐元素相乘再求和",
                                 "you implemented the 'true convolution' of math textbooks (flip the kernel first). "
                                 "PyTorch's conv2d actually computes a cross-correlation: the kernel is not flipped, "
                                 "just multiplied element by element and summed"))
            return report(name, False,
                          tr(f"图 {img.shape}、核 {k.shape} 时数值不一致（最大差 {np.abs(got - exp).max():.3g}）",
                             f"for image {img.shape} and kernel {k.shape} the values don't match "
                             f"(largest difference {np.abs(got - exp).max():.3g})"),
                          tr("每个输出位置 = (img[i:i+kh, j:j+kw] * kernel).sum()",
                             "each output position = (img[i:i+kh, j:j+kw] * kernel).sum()"))
    return report(name, True)


def cnn_param_count(n):
    """Exercise E3: total number of trainable parameters of the small CNN (the reference value is computed
    by building a network with the same structure and summing)."""
    name = tr("小 CNN 的参数量", "parameter count of the small CNN")
    try:
        v = int(n)
        if v != float(n):
            raise ValueError
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个整数，实际是 {n!r}", f"expected an integer, got {n!r}"))
    exp = _ref_param_count()
    if v == exp - 8 - 16 - 10:
        return report(name, False, tr(f"期望 {exp}，实际 {v}——只差三层的偏置",
                                      f"expected {exp}, got {v}: exactly the biases of three layers are missing"),
                      tr("每个输出通道 / 输出神经元各有 1 个偏置：Conv2d(8→16) 有 16 个偏置",
                         "each output channel / output neuron has 1 bias: Conv2d(8→16) has 16 biases"))
    return report(name, v == exp, tr(f"期望 {exp}，实际 {v}", f"expected {exp}, got {v}"),
                  tr("Conv2d 参数 = 输出通道 × 输入通道 × k × k + 输出通道（偏置）；"
                     "Linear 的输入维度要先用尺寸公式算出：28 → 26 → 13 → 11 → 5，所以是 16×5×5；"
                     "ReLU / MaxPool / Flatten 没有参数",
                     "Conv2d parameters = output channels × input channels × k × k + output channels (biases). "
                     "Work out the Linear's input dimension with the size formula first: 28 → 26 → 13 → 11 → 5, "
                     "so it's 16×5×5. ReLU / MaxPool / Flatten have no parameters"))


def conv_layout(fn):
    """Exercise E4: turn the Embedding output (N, L, C) into the (N, C, L) that Conv1d expects."""
    import torch

    name = tr("Embedding → Conv1d 的维度转换", "Embedding → Conv1d dimension conversion")
    emb = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)    # N=2, L=5, C=3
    ok, got = safe_call(name, fn, emb.clone())
    if not ok:
        return False
    if not isinstance(got, torch.Tensor):
        return report(name, False, tr(f"应返回 torch.Tensor，实际是 {type(got).__name__}",
                                      f"should return a torch.Tensor, got {type(got).__name__}"))
    if tuple(got.shape) != (2, 3, 5):
        return report(name, False, tr(f"输入 (N, L, C) = (2, 5, 3) 时应返回 (2, 3, 5)，实际 {tuple(got.shape)}",
                                      f"for input (N, L, C) = (2, 5, 3) it should return (2, 3, 5), got {tuple(got.shape)}"),
                      tr("交换第 1、2 维：x.transpose(1, 2)", "swap dimensions 1 and 2: x.transpose(1, 2)"))
    if not torch.equal(got, emb.transpose(1, 2)):
        return report(name, False, tr("shape 对了，但数值被打乱了", "the shape is right, but the values are scrambled"),
                      tr("reshape / view 只是按内存顺序重新切块，不会交换维度——"
                         "每个位置的词向量被拆散了。用 x.transpose(1, 2) 或 x.permute(0, 2, 1)",
                         "reshape / view only re-slices the data in memory order; it doesn't swap dimensions, so the "
                         "word vector at each position gets torn apart. Use x.transpose(1, 2) or x.permute(0, 2, 1)"))
    return report(name, True)


def textcnn_shapes(model):
    """TextCNN's shape contract: int64 word ids of shape (8, 256) in -> logits of shape (8, 2) out.

    Accepts the class (instantiated with vocab_size=20000) or an already built instance (its device and
    mode are left unchanged). It also tests once more with inputs of length 100: global max pooling
    doesn't depend on the sequence length.
    """
    import torch

    name = tr("TextCNN 的输入输出形状", "TextCNN input and output shapes")
    if isinstance(model, type):
        ok, model = safe_call(name, model, 20000)
        if not ok:
            return False
    if not isinstance(model, torch.nn.Module):
        return report(name, False, tr(f"应传入 nn.Module 的类或实例，实际是 {type(model).__name__}",
                                      f"expected an nn.Module class or instance, got {type(model).__name__}"))
    try:
        device = next(model.parameters()).device
    except StopIteration:
        return report(name, False, tr("模型没有任何参数——检查 __init__ 里是否定义了 Embedding / Conv1d / Linear",
                                      "the model has no parameters at all. Check that __init__ defines the "
                                      "Embedding / Conv1d / Linear layers"))
    for L in (256, 100):
        x = torch.randint(2, 100, (8, L), dtype=torch.int64, device=device)
        try:
            with torch.no_grad():
                out = model(x)
        except NotImplementedError:
            return report(name, False, tr("forward 还没有实现（仍是 NotImplementedError）",
                                          "forward is not implemented yet (it still raises NotImplementedError)"))
        except RuntimeError as e:
            msg = str(e)
            hint = (tr("Embedding 输出 (N, L, C)，Conv1d 要的是 (N, C, L)：卷积之前先 .transpose(1, 2)",
                       "Embedding outputs (N, L, C), but Conv1d expects (N, C, L): call .transpose(1, 2) before the convolution")
                    if "channels" in msg else
                    tr("先用 print(x.shape) 逐层打印形状，找到第一个对不上的地方",
                       "print the shape layer by layer with print(x.shape) and find the first place where it doesn't match"))
            if L == 100 and "channels" not in msg:
                hint = tr("长度 256 能跑、长度 100 报错：说明你按固定长度展平了。"
                          "TextCNN 应在时间维上做全局 max pooling：.max(dim=2).values",
                          "length 256 works but length 100 fails: you flattened for a fixed length. "
                          "TextCNN should do global max pooling over the time dimension: .max(dim=2).values")
            return report(name, False, tr(f"输入 (8, {L}) 时运行出错 RuntimeError: {msg[:160]}",
                                          f"error with input (8, {L}): RuntimeError: {msg[:160]}"), hint)
        except Exception as e:  # noqa: BLE001
            return report(name, False, tr(f"输入 (8, {L}) 时运行出错 {type(e).__name__}: {e}",
                                          f"error with input (8, {L}): {type(e).__name__}: {e}"))
        if not isinstance(out, torch.Tensor) or tuple(out.shape) != (8, 2):
            shape = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
            return report(name, False, tr(f"输入 (8, {L}) 时输出应为 (8, 2)，实际 {shape}",
                                          f"for input (8, {L}) the output should be (8, 2), got {shape}"),
                          tr("最后一层 nn.Linear(n_filters × 核的种类数, 2)；输出 logits，不要 softmax",
                             "the last layer is nn.Linear(n_filters × number of kernel widths, 2); output logits, no softmax"))
    return report(name, True)


# ---------- Lecture: training results (ranges from local measurements) ----------
def mnist_cnn_accuracy(acc):
    return _in_range(tr("MNIST 小 CNN 测试准确率", "MNIST small CNN test accuracy"), acc, 0.96, 0.99,
                     tr("Conv(1→32,3×3,pad 1) → ReLU → MaxPool → Conv(32→64,3×3,pad 1) → ReLU → MaxPool → "
                        "Linear(64×7×7, 10)；Adam 1e-3、batch 64、3 epochs，训练用前 1 万张；本机实测约 0.975",
                        "Conv(1→32,3×3,pad 1) → ReLU → MaxPool → Conv(32→64,3×3,pad 1) → ReLU → MaxPool → "
                        "Linear(64×7×7, 10); Adam 1e-3, batch 64, 3 epochs, trained on the first 10,000 images; "
                        "measured locally: about 0.975"))


def initial_loss(loss):
    return _in_range(tr("训练前的初始损失（10 类）", "initial loss before training (10 classes)"), loss, 2.15, 2.45,
                     tr("第 9 周诊断配方第一条：随机初始化的 10 类分类器，初始交叉熵应 ≈ ln(10) = 2.303。"
                        "明显偏离说明训练前就有东西不对，例如：输出层的类别数或标签编码不对（输出 100 类时约 ln100 = 4.6）、"
                        "末层偏置或初始化尺度过大、用错了损失函数、数据/标签有问题。"
                        "注意：先 softmax 再进 CrossEntropyLoss 的错误在初始损失上看不出来（初始时各类概率都≈0.1，"
                        "当成 logits 再算一次交叉熵仍≈ln10）；它要看训练后的损失是否卡在一块下不去的地板上"
                        "（理论下限约 1.46，第 9 周雷 c）",
                        "step one of the week 9 diagnosis recipe: a randomly initialized 10-class classifier should start "
                        "with a cross-entropy of ≈ ln(10) = 2.303. A clear deviation means something is wrong before "
                        "training even starts, for example: the wrong number of classes in the output layer or the wrong "
                        "label encoding (with 100 output classes it's about ln100 = 4.6), a last-layer bias or "
                        "initialization scale that's too large, the wrong loss function, or a problem with the data/labels. "
                        "Note: the mistake of applying softmax before CrossEntropyLoss doesn't show up in the initial loss "
                        "(at the start every class has a probability of ≈0.1, and treating those as logits and computing "
                        "the cross-entropy again still gives ≈ln10). To catch it, check whether the loss after training "
                        "gets stuck on a floor it can't go below (theoretical minimum about 1.46, week 9 bug c)"))


def cifar_blitz_accuracy(acc, n_train=50000):
    """The official blitz network + SGD(1e-3, momentum 0.9) + batch 4 + 2 epochs.

    n_train=50000 (full configuration; the official page reports 55%): range [0.52, 0.58];
    n_train=10000 (subset configuration for slow machines): range [0.32, 0.45] (measured locally: 0.37-0.39).
    """
    hint = tr("照搬官方教程：Normalize((0.5,)*3, (0.5,)*3)、batch_size=4、"
              "SGD(lr=0.001, momentum=0.9)、CrossEntropyLoss、2 个 epoch",
              "follow the official tutorial exactly: Normalize((0.5,)*3, (0.5,)*3), batch_size=4, "
              "SGD(lr=0.001, momentum=0.9), CrossEntropyLoss, 2 epochs")
    if n_train == 50000:
        return _in_range(tr("CIFAR-10 blitz CNN 测试准确率（完整 50k）", "CIFAR-10 blitz CNN test accuracy (full 50k)"),
                         acc, 0.52, 0.58,
                         hint + tr("；官方页报告 55%（随 PyTorch 版本浮动约 ±3 个百分点）",
                                   "; the official page reports 55% (varies by about ±3 percentage points across PyTorch versions)"))
    if n_train == 10000:
        return _in_range(tr("CIFAR-10 blitz CNN 测试准确率（1 万张子集）", "CIFAR-10 blitz CNN test accuracy (10,000-image subset)"),
                         acc, 0.32, 0.45, hint)
    return report(tr("CIFAR-10 blitz CNN 测试准确率", "CIFAR-10 blitz CNN test accuracy"), False,
                  tr(f"只有 n_train=50000（完整配置）与 n_train=10000（子集）两档自查区间，实际传入 {n_train}",
                     f"self-check ranges exist only for n_train=50000 (full configuration) and n_train=10000 (subset); "
                     f"got {n_train}"))


def tfidf_baseline(acc):
    return _in_range(tr("TF-IDF + 逻辑回归基线", "TF-IDF + logistic regression baseline"), acc, 0.85, 0.88,
                     tr("与第 6 周完全相同：TfidfVectorizer(min_df=2) 只在训练集上 fit，"
                        "LogisticRegression(max_iter=1000)；本机实测 0.8665",
                        "exactly the same as week 6: TfidfVectorizer(min_df=2) fit on the training set only, "
                        "LogisticRegression(max_iter=1000); measured locally: 0.8665"))


def textcnn_accuracy(acc):
    return _in_range(tr("TextCNN 测试准确率", "TextCNN test accuracy"), acc, 0.70, 0.88,
                     tr("从零 Embedding(·, 64)、核宽 3/4/5 各 64 个、全局 max pooling、dropout 0.5、"
                        "Adam 1e-3、batch 64、5 epochs；本机实测约 0.77（15 epochs 约 0.81–0.82）。"
                        "明显低于 0.70：先查 transpose(1, 2) 与 max(dim=2) 的维度",
                        "Embedding(·, 64) from scratch, 64 kernels each of width 3/4/5, global max pooling, dropout 0.5, "
                        "Adam 1e-3, batch 64, 5 epochs; measured locally: about 0.77 (about 0.81–0.82 with 15 epochs). "
                        "Clearly below 0.70: check the dimensions in transpose(1, 2) and max(dim=2) first"))


def imdb_board(df):
    """Cross-week IMDB comparison table: columns model / test_acc / week, with at least a TF-IDF baseline row and a TextCNN row."""
    name = tr("IMDB 跨周对比表", "IMDB cross-week comparison table")
    try:
        cols = list(df.columns)
        rows = df.to_dict("records")
    except AttributeError:
        return report(name, False, tr(f"应传入 pandas DataFrame，实际是 {type(df).__name__}",
                                      f"expected a pandas DataFrame, got {type(df).__name__}"))
    if tuple(cols[:3]) != BOARD_COLUMNS:
        return report(name, False, tr(f"前三列应依次为 {list(BOARD_COLUMNS)}，实际 {cols}",
                                      f"the first three columns should be {list(BOARD_COLUMNS)} in that order, got {cols}"),
                      tr("第 11、13、14 周会往同一张表追加行，列名必须固定",
                         "weeks 11, 13, and 14 append rows to the same table, so the column names must stay fixed"))
    for r in rows:
        try:
            a = float(r["test_acc"])
        except (TypeError, ValueError):
            return report(name, False, tr(f"test_acc 应是数，实际出现 {r['test_acc']!r}",
                                          f"test_acc should be a number, found {r['test_acc']!r}"))
        if not 0.0 <= a <= 1.0:
            return report(name, False, tr(f"test_acc 应在 [0, 1] 内，实际出现 {a}",
                                          f"test_acc should be within [0, 1], found {a}"))
    models = " ".join(str(r["model"]).lower() for r in rows)
    if "tf-idf" not in models or "textcnn" not in models:
        return report(name, False, tr("表里至少要有 TF-IDF + LR 基线与 TextCNN 两行",
                                      "the table needs at least two rows: the TF-IDF + LR baseline and TextCNN"),
                      tr('model 列的写法沿用 "TF-IDF + LR"、"TextCNN (...)"',
                         'write the model column as before: "TF-IDF + LR", "TextCNN (...)"'))
    return report(name, True)


# ---------- Homework: research experiment 2 (checks structure only, not values) ----------
def _accs_of(v):
    if isinstance(v, dict):
        v = v.get("accs")
    return list(v)


def kernel_width_results(results):
    """Expected structure: results[k] = [test accuracies of 3 seeds], with k in {2, 3, 5, 7}.
    results[k] = {"accs": [...], ...} is accepted too. Only the structure and "seeds / kernel widths really
    changed" are checked, not the values."""
    name = tr("核宽实验结果结构", "structure of the kernel-width experiment results")
    if not isinstance(results, dict):
        return report(name, False, tr(f"results 应是 dict，实际是 {type(results).__name__}",
                                      f"results should be a dict, got {type(results).__name__}"))
    try:
        keys = {int(k) for k in results}
    except (TypeError, ValueError):
        return report(name, False, tr(f"键应是核宽（整数），实际 {list(results)}",
                                      f"keys should be kernel widths (integers), got {list(results)}"))
    if keys != set(KERNEL_WIDTHS):
        return report(name, False, tr(f"应恰好覆盖核宽 {list(KERNEL_WIDTHS)}，实际 {sorted(keys)}",
                                      f"should cover exactly the kernel widths {list(KERNEL_WIDTHS)}, got {sorted(keys)}"))
    table = {}
    for k, v in results.items():
        try:
            accs = [float(a) for a in _accs_of(v)]
        except (TypeError, ValueError, AttributeError):
            return report(name, False, tr(f"results[{k}] 应是准确率列表（或含 'accs' 的 dict），实际 {v!r}",
                                          f"results[{k}] should be a list of accuracies (or a dict with 'accs'), got {v!r}"))
        if len(accs) != N_SEEDS:
            return report(name, False, tr(f"results[{k}] 应有 {N_SEEDS} 个种子的结果，实际 {len(accs)} 个",
                                          f"results[{k}] should hold the results of {N_SEEDS} seeds, got {len(accs)}"),
                          tr("同一核宽跑 seed 0/1/2 三次——少于 3 个种子无法报告均值 ± 标准差",
                             "run each kernel width three times with seed 0/1/2; with fewer than 3 seeds you can't "
                             "report mean ± standard deviation"))
        if not all(np.isfinite(a) and 0.0 <= a <= 1.0 for a in accs):
            return report(name, False, tr(f"results[{k}] 里有不在 [0, 1] 的值：{accs}",
                                          f"results[{k}] contains values outside [0, 1]: {accs}"))
        if len(set(accs)) == 1:
            return report(name, False, tr(f"results[{k}] 的 3 个种子结果完全相同：{accs}",
                                          f"the 3 seed results in results[{k}] are identical: {accs}"),
                          tr("每次 run 开头调用 experiments.set_seed(seed)，且 seed 要真的不同",
                             "call experiments.set_seed(seed) at the start of every run, and make sure the seeds really differ"))
        table[int(k)] = tuple(accs)
    if len(set(table.values())) == 1:
        return report(name, False, tr("4 种核宽的结果一模一样——核宽大概没有真正传进模型",
                                      "the results of all 4 kernel widths are identical; the kernel width probably "
                                      "never reached the model"),
                      tr("检查构造模型时是否用了循环变量 k：SingleWidthCNN(V, k=k)",
                         "check that you used the loop variable k when building the model: SingleWidthCNN(V, k=k)"))
    return report(name, True)


# ---------- Lecture S2, research-methods interlude: error analysis and data mismatch ----------
# Ranges come from the measurements in the 8a investigation: the official blitz Net (50k, 2 epochs, batch 4,
# SGD 1e-3/0.9), seeds 42 / 0 / 1, CPU with 2 threads. A net trained on MPS is slightly different (seed 42
# test accuracy 0.5559 vs 0.5567 on CPU); the margins cover that.
# Value ranges are enforced only when N_TRAIN = 50000 (full configuration); the N_TRAIN = 10000 subset
# configuration checks only structure and arithmetic.
# Naming (8a review W10-1): first 5000 images of the official test set = training-dev set (clean, same
# distribution, used for looking at errors); last 5000 images + contrast severity 2 = target dev set
# ("lab B": no looking at errors, no tuning, only the overall error). Parameter names and dict keys
# (y_dev, "dev", etc.) keep the old names; all text shown to learners uses the new names.
N_DEV = 5000
HUMAN_ACCURACY = 0.9391          # Ho-Phuoc 2018 (arXiv:1811.07270): average human accuracy on CIFAR-10


def _subset_note(name, n_train):
    if n_train == 50000:
        return False
    print(tr(f"   （{name}：N_TRAIN = {n_train} 的子集配置下模型弱得多，只检查结构与算术，不卡数值区间）",
             f"   ({name}: with the N_TRAIN = {n_train} subset configuration the model is much weaker, so only "
             f"structure and arithmetic are checked, not value ranges)"))
    return True


def error_sample(idx, y_dev, pred_dev, n=100):
    """Indices of 100 training-dev errors: no duplicates, all within the training-dev set (the first 5000
    images of the official test set), and all mispredicted."""
    name = tr("100 个训练-开发集错例", "100 training-dev errors")
    try:
        idx = np.asarray(idx)
        yt, yp = np.asarray(y_dev), np.asarray(pred_dev)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入三个数组：sample（下标）、train_dev_y、train_dev_pred",
                                      "expected three arrays: sample (indices), train_dev_y, train_dev_pred"))
    if idx.shape != (n,) or not np.issubdtype(idx.dtype, np.integer):
        return report(name, False, tr(f"sample 应是 {n} 个整数下标，实际形状 {idx.shape}、类型 {idx.dtype}",
                                      f"sample should be {n} integer indices, got shape {idx.shape} and dtype {idx.dtype}"))
    if len(set(idx.tolist())) != n:
        return report(name, False, tr("下标有重复", "there are duplicate indices"),
                      tr("无放回地抽：rng.choice(wrong, size=100, replace=False)",
                         "sample without replacement: rng.choice(wrong, size=100, replace=False)"))
    if idx.min() < 0 or idx.max() >= min(len(yt), N_DEV):
        return report(name, False, tr(f"下标应在 [0, {N_DEV}) 内：只从训练-开发集（官方测试集的前 5000 张）里抽",
                                      f"indices should be in [0, {N_DEV}): sample only from the training-dev set "
                                      f"(the first 5000 images of the official test set)"),
                      tr("目标开发集（后 5000 张）不看错例；如果你拿的是全部 1 万张测试图的下标，先切出前 5000 张",
                         "you don't look at errors in the target dev set (the last 5000 images); if you took indices "
                         "over all 10,000 test images, slice out the first 5000 first"))
    return report(name, bool(np.all(yt[idx] != yp[idx])),
                  tr("抽到的样本里混进了预测正确的图", "the sample includes images that were predicted correctly"),
                  tr("先找出预测错的下标 wrong = np.flatnonzero(train_dev_pred != train_dev_y)，再从 wrong 里抽 100 个",
                     "first find the mispredicted indices, wrong = np.flatnonzero(train_dev_pred != train_dev_y), "
                     "then draw 100 from wrong"))


def _tag_lists(tags):
    """Normalize tags to "one list of tags per image"; returns None if the format is wrong."""
    if not isinstance(tags, (list, tuple)):
        return None
    out = []
    for t in tags:
        if not isinstance(t, (list, tuple, set)) or not all(isinstance(s, str) for s in t):
            return None
        out.append([s for s in t if s.strip()])          # empty strings don't count as tags
    return out


def error_tags(tags, n=100):
    """Hand-assigned tags: tags[k] is the list of tags (strings, possibly several) of error k.

    Hand-assigned tags can't be graded automatically, so only the structure is checked; when one category
    covers more than 60%, a note suggests splitting it (Ng: split an 'other' category that grows too large)."""
    name = tr("错例的人工标签", "hand-assigned error tags")
    lists = _tag_lists(tags)
    if lists is None:
        return report(name, False, tr("tags 应是列表，每个元素是一张图的标签列表（字符串），例如 [['背景主导'], ['暗', '太小'], ...]",
                                      "tags should be a list whose elements are each image's list of tags (strings), "
                                      "e.g. [['background-dominated'], ['dark', 'too small'], ...]"),
                      tr("单个标签也写成列表：['背景主导']", "write a single tag as a list too: ['background-dominated']"))
    if len(lists) != n:
        return report(name, False, tr(f"tags 应有 {n} 个元素（每张错例一个），实际 {len(lists)} 个",
                                      f"tags should have {n} elements (one per error), got {len(lists)}"))
    empty = [k for k, t in enumerate(lists) if not t]
    if empty:
        more = ' …' if len(empty) > 8 else ''
        return report(name, False, tr(f"还有 {len(empty)} 张图没有标签（编号 {empty[:8]}{more}）",
                                      f"{len(empty)} images still have no tags (numbers {empty[:8]}{more})"),
                      tr("每张图至少一个标签；实在归不进任何一类，就单独记一个'其他'",
                         "every image needs at least one tag; if it really fits no category, tag it 'other'"))
    counts = {}
    for t in lists:
        for s in set(t):
            counts[s] = counts.get(s, 0) + 1
    if len(counts) < 3:
        return report(name, False, tr(f"只分出了 {len(counts)} 类——类别定义得太粗，至少分出 3 类",
                                      f"only {len(counts)} categories: they are defined too coarsely; use at least 3"),
                      tr("常见的类别：非典型外观、太小或被截断、背景主导、太暗或对比度低、清晰典型（模型就是错了）",
                         "common categories: atypical appearance, too small or cut off, background-dominated, too dark "
                         "or low contrast, clear and typical (the model is simply wrong)"))
    top, c = max(counts.items(), key=lambda kv: kv[1])
    if c > 0.6 * n:
        print(tr(f"   注意：『{top}』占了 {c}/{n}，考虑把它再拆细（Ng：'其他'类太大时要细分）",
                 f"   Note: '{top}' covers {c}/{n}; consider splitting it further (Ng: split an 'other' category that grows too large)"))
    return report(name, True)


def _ref_ceiling(tags, error):
    counts = {}
    for t in tags:
        for s in set(t):
            counts[s] = counts.get(s, 0) + 1
    return {s: (c, 100 * error * c / len(tags)) for s, c in counts.items()}


def ceiling_table(fn):
    """The learner's ceiling_table(tags, error) (error is the error on the data whose errors were examined,
    i.e. the training-dev set) -> {category: (count, ceiling in percentage points)}."""
    name = tr("收益上限表 ceiling_table", "ceiling table: ceiling_table")
    cases = [
        ([["dark"]] * 50 + [["small"]] * 30 + [["small", "dark"]] * 20, 0.44),    # one image with two tags
        ([["a"]] * 30 + [["b"]] * 10, 0.5),                                       # not 100 images
    ]
    for tags, err in cases:
        want = _ref_ceiling(tags, err)
        ok, out = safe_call(name, fn, [list(t) for t in tags], err)
        if not ok:
            return False
        if not isinstance(out, dict) or set(out) != set(want):
            return report(name, False, tr(f"应返回以类别为键的 dict，键为 {sorted(want)}，实际 {out!r}",
                                          f"should return a dict keyed by category, with keys {sorted(want)}, got {out!r}"))
        for k, (c, ceil) in want.items():
            try:
                gc, gceil = int(out[k][0]), float(out[k][1])
            except (TypeError, ValueError, IndexError, KeyError):
                return report(name, False, tr(f"out[{k!r}] 应是 (张数, 收益上限) 两个数，实际 {out[k]!r}",
                                              f"out[{k!r}] should be two numbers (count, ceiling), got {out[k]!r}"))
            if gc != c:
                return report(name, False, tr(f"测试例里 {k!r} 应有 {c} 张，实际 {gc}",
                                              f"in the test case {k!r} should have {c} images, got {gc}"),
                              tr("一张图有两个标签时，两类各计一次",
                                 "when an image has two tags, it counts once for each category"))
            if not math.isclose(gceil, ceil, abs_tol=0.05):
                hint = tr("收益上限 = 看错例那份数据（训练-开发集）的误差 × 该类张数 / 错例张数 × 100（以百分点表示）",
                          "ceiling = error on the data whose errors you examined (the training-dev set) × count of "
                          "this category / number of errors × 100 (in percentage points)")
                if math.isclose(gceil, ceil / 100, abs_tol=5e-4):
                    hint = tr("以百分点表示：再乘 100（0.308 → 30.8 个百分点）",
                              "express it in percentage points: multiply by 100 (0.308 → 30.8 percentage points)")
                elif math.isclose(gceil, 100 * err * c / 100, abs_tol=0.05):
                    hint = tr("分母是错例的张数 len(tags)，不要写死成 100",
                              "the denominator is the number of errors, len(tags); don't hard-code 100")
                elif math.isclose(gceil, 100 * err * c / sum(len(t) for t in tags), abs_tol=0.05):
                    hint = tr("分母是错例的张数 len(tags)，不是标签的总个数——一张图两个标签时两类各计一次，比例加起来可以超过 1",
                              "the denominator is the number of errors, len(tags), not the total number of tags. An "
                              "image with two tags counts once for each category, so the fractions can add up to more than 1")
                return report(name, False, tr(f"测试例（误差 {err}）里 {k!r} 的收益上限应为 {ceil:.1f}，实际 {gceil:.3g}",
                                              f"in the test case (error {err}) the ceiling for {k!r} should be {ceil:.1f}, got {gceil:.3g}"),
                              hint)
    return report(name, True)


def mismatch_table(t, n_train=50000):
    """t = {"human", "train", "train_dev", "dev"} (errors, as decimals between 0 and 1) plus
    {"avoidable_bias", "variance", "mismatch"}. "dev" is the error on the target dev set (lab B); the key
    keeps its old name.

    Measured locally (3 seeds, CPU): training (train[:10000], eval mode) 0.421-0.435; training-dev (the clean
    first 5000 images) 0.431-0.453; target dev (last 5000 images + contrast severity 2) 0.606-0.657; human
    0.061 (Ho-Phuoc 2018)."""
    name = tr("偏差 / 方差 / 数据错配表", "bias / variance / data mismatch table")
    keys = ("human", "train", "train_dev", "dev", "avoidable_bias", "variance", "mismatch")
    if not isinstance(t, dict) or not all(k in t for k in keys):
        return report(name, False, tr(f"应是含 {list(keys)} 的 dict（误差用 0–1 的小数）",
                                      f"should be a dict with {list(keys)} (errors as decimals between 0 and 1)"))
    try:
        v = {k: float(t[k]) for k in keys}
    except (TypeError, ValueError):
        return report(name, False, tr("表里的每一项都应是数", "every entry of the table should be a number"))
    if any(not 0.0 <= v[k] <= 1.0 for k in keys[:4]):
        shown = {k: round(v[k], 3) for k in keys[:4]}
        return report(name, False, tr(f"误差应是 0–1 的小数，实际 {shown}",
                                      f"errors should be decimals between 0 and 1, got {shown}"),
                      tr("误差 = 1 − 准确率；不要写成百分数", "error = 1 − accuracy; don't write it as a percentage"))
    gaps = {"avoidable_bias": v["train"] - v["human"], "variance": v["train_dev"] - v["train"],
            "mismatch": v["dev"] - v["train_dev"]}
    bad = [k for k in gaps if not math.isclose(gaps[k], v[k], abs_tol=1e-6)]
    if bad:
        return report(name, False, tr(f"{bad} 与表里的误差对不上", f"{bad} don't match the errors in the table"),
                      tr("可避免偏差 = 训练 − 人类；方差 = 训练-开发 − 训练；数据错配 = 目标开发 − 训练-开发",
                         "avoidable bias = training − human; variance = training-dev − training; "
                         "data mismatch = target dev − training-dev"))
    if not math.isclose(v["human"], 1 - HUMAN_ACCURACY, abs_tol=0.02):
        return report(name, False, tr(f"人类水平误差约 6%（Ho-Phuoc 2018：人类平均准确率 93.91%），实际 {v['human']:.3f}",
                                      f"human-level error is about 6% (Ho-Phuoc 2018: average human accuracy 93.91%), "
                                      f"got {v['human']:.3f}"))
    if _subset_note(name, n_train):
        return report(name, True)
    for k, label, lo, hi, what in (("train", tr("训练", "training"), 0.33, 0.52,
                                    tr("训练集前 1 万张，eval 模式", "first 10,000 training images, eval mode")),
                                   ("train_dev", tr("训练-开发", "training-dev"), 0.36, 0.54,
                                    tr("训练-开发集：干净的前 5000 张", "training-dev set: the clean first 5000 images")),
                                   ("dev", tr("目标开发", "target dev"), 0.50, 0.75,
                                    tr("目标开发集：后 5000 张加对比度严重度 2",
                                       "target dev set: the last 5000 images with contrast severity 2"))):
        if not lo <= v[k] <= hi:
            return report(name, False, tr(f"{label}误差（键 \"{k}\"）应在 [{lo}, {hi}]（{what}），实际 {v[k]:.3f}",
                                          f"the {label} error (key \"{k}\") should be in [{lo}, {hi}] ({what}), got {v[k]:.3f}"),
                          tr("误差 = 1 − 准确率；predict 之前模型要切到 eval 模式（predict 里已写好）",
                             "error = 1 − accuracy; the model must be switched to eval mode before predicting "
                             "(predict already does this)"))
    return report(name, True)


def contrast(fn):
    """The learner's contrast(u8, c): compared pixel by pixel (difference <= 1) with the contrast corruption
    adapted from CIFAR-10-C in zero2researcher.shift."""
    from ..shift import SEVERITY, corrupt_cifar

    name = tr("对比度腐蚀 contrast", "contrast corruption: contrast")
    rng = np.random.default_rng(10)
    x = rng.integers(0, 256, size=(3, 32, 32, 3)).astype(np.uint8)
    x[1] = np.clip(x[1] // 2 + 100, 0, 255)                       # a bright image whose contrast is already low
    x[2, ..., 0] = 250                                            # an image whose red channel is almost saturated
    for s, c in enumerate(SEVERITY["contrast"], start=1):
        ok, got = safe_call(name, fn, x.copy(), c)
        if not ok:
            return False
        want = corrupt_cifar(x, "contrast", s)
        if not isinstance(got, np.ndarray) or got.shape != x.shape:
            shape = got.shape if isinstance(got, np.ndarray) else type(got).__name__
            return report(name, False, tr(f"应返回与输入同形状 {x.shape} 的数组，实际 {shape}",
                                          f"should return an array with the same shape as the input, {x.shape}, got {shape}"))
        if got.dtype != np.uint8:
            return report(name, False, tr(f"应返回 uint8（0–255），实际 dtype {got.dtype}",
                                          f"should return uint8 (0–255), got dtype {got.dtype}"),
                          tr("最后乘 255 再转回 uint8：np.uint8(...)，与上游一样直接截断",
                             "finally multiply by 255 and convert back to uint8 with np.uint8(...), truncating just as upstream does"))
        diff = np.abs(got.astype(int) - want.astype(int)).max()
        if diff > 1:
            f = x / 255.0
            hint = tr("上游的写法：x = u8 / 255；m = 每张图、每个通道的均值（axis=(1, 2)，keepdims=True）；"
                      "np.uint8(np.clip((x − m) × c + m, 0, 1) × 255)",
                      "the upstream version: x = u8 / 255; m = the mean of each image and channel (axis=(1, 2), "
                      "keepdims=True); np.uint8(np.clip((x − m) × c + m, 0, 1) × 255)")
            for axis, msg in (((0, 1, 2), tr("均值要按每张图分别算，不要对整批图求",
                                             "compute the mean separately for each image, not over the whole batch")),
                              ((1, 2, 3), tr("均值要按每个通道分别算：axis=(1, 2)，不要把 3 个通道混在一起",
                                             "compute the mean separately for each channel: axis=(1, 2); don't mix the 3 channels together")),
                              (None, tr("均值要按每张图、每个通道分别算：axis=(1, 2)",
                                        "compute the mean separately for each image and each channel: axis=(1, 2)"))):
                m = f.mean(axis=axis, keepdims=True)
                if np.abs((np.clip((f - m) * c + m, 0, 1) * 255).astype(np.uint8).astype(int) - got.astype(int)).max() <= 1:
                    hint = msg
                    break
            return report(name, False, tr(f"c = {c} 时与参考结果最多差 {diff}（允许 ≤ 1）",
                                          f"for c = {c} the result differs from the reference by up to {diff} (≤ 1 allowed)"),
                          hint)
    return report(name, True)


def corruption_sweep(results, clean_acc, n_train=50000):
    """results[corruption name] = [accuracies at severities 1-5], containing at least "contrast"; clean_acc is
    the accuracy on the (clean) training-dev set.

    Measured locally (clean 0.547-0.569): contrast severity 3 is 24-28 percentage points below clean, and
    severity 5 is 33-39 percentage points below severity 1."""
    name = tr("腐蚀扫描", "corruption sweep")
    if not isinstance(results, dict) or "contrast" not in results:
        return report(name, False, tr("results 应是 {腐蚀名: [严重度 1–5 的准确率]}，至少包含 'contrast'",
                                      "results should be {corruption name: [accuracies at severities 1–5]}, "
                                      "containing at least 'contrast'"))
    try:
        rows = {k: np.asarray(v, dtype=float) for k, v in results.items()}
        clean = float(clean_acc)
    except (TypeError, ValueError):
        return report(name, False, tr("准确率应是数", "accuracies should be numbers"))
    if any(r.shape != (5,) for r in rows.values()):
        return report(name, False, tr("每种腐蚀都要有 5 个严重度的准确率",
                                      "every corruption needs accuracies at all 5 severities"))
    if any(np.any((r < 0) | (r > 1)) for r in rows.values()) or not 0 <= clean <= 1:
        return report(name, False, tr("准确率应在 0–1 之间", "accuracies should be between 0 and 1"))
    if _subset_note(name, n_train):
        return report(name, True)
    c = rows["contrast"]
    return report(name, c[2] < clean - 0.15 and c[4] < c[0] - 0.2,
                  tr(f"对比度扰动应让准确率明显下降（本机严重度 3 掉约 25 个百分点），实际 {np.round(c, 3).tolist()}，干净 {clean:.3f}",
                     f"the contrast perturbation should clearly lower the accuracy (locally severity 3 drops about "
                     f"25 percentage points), got {np.round(c, 3).tolist()}, clean {clean:.3f}"),
                  tr("腐蚀要加在 uint8 原图（0–255）上，再做与训练时相同的 ToTensor + Normalize（predict 里已写好）",
                     "apply the corruption to the original uint8 images (0–255), then the same ToTensor + Normalize "
                     "as in training (predict already does this)"))


def batch_correction(before, after, n_train=50000):
    """Accuracy on the target dev set (lab B: last 5000 images + contrast severity 2) before and after the
    correction. Measured locally: 0.383 / 0.394 -> 0.485 / 0.487 (seeds 42 / 0)."""
    name = tr("批次校正（通道均值与标准差对齐到训练集）",
              "batch correction (channel means and standard deviations aligned to the training set)")
    try:
        b, a = float(before), float(after)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：校正前、校正后的准确率",
                                      "expected two numbers: the accuracy before and after the correction"))
    if not (0 <= b <= 1 and 0 <= a <= 1):
        return report(name, False, tr(f"准确率应在 0–1 之间，实际 {b}, {a}",
                                      f"accuracies should be between 0 and 1, got {b}, {a}"))
    if _subset_note(name, n_train):
        return report(name, a > b, tr(f"校正后应有回升，实际 {b:.3f} → {a:.3f}",
                                      f"the accuracy should recover after the correction, got {b:.3f} → {a:.3f}"),
                      tr("每个通道：(x − 这一批的均值) / 这一批的标准差 × 训练集标准差 + 训练集均值",
                         "for each channel: (x − this batch's mean) / this batch's standard deviation × the training "
                         "set's standard deviation + the training set's mean"))
    return report(name, a - b > 0.05, tr(f"校正后应明显回升（本机约 +10 个百分点），实际 {b:.3f} → {a:.3f}",
                                         f"the accuracy should clearly recover after the correction (about +10 "
                                         f"percentage points locally), got {b:.3f} → {a:.3f}"),
                  tr("对整批图求每个通道的均值和标准差（axis=(0, 1, 2)，在 0–1 尺度上），"
                     "再算 (x − 批次均值) / 批次标准差 × 训练集标准差 + 训练集均值",
                     "compute each channel's mean and standard deviation over the whole batch (axis=(0, 1, 2), on the "
                     "0–1 scale), then compute (x − batch mean) / batch standard deviation × training-set standard "
                     "deviation + training-set mean"))
