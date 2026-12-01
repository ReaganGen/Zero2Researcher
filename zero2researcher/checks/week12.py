"""Week 12 self-checks. Usage: from zero2researcher.checks import week12 as ck; ck.bigram_nll(nll)

For function exercises, pass the function itself (no parentheses), e.g. ck.get_batch_shapes(get_batch);
the other checks take the number or object you computed. Training results are checked against a
range: the value measured locally ± a margin.

References: the bigram part follows lecture 1 of Karpathy's makemore (https://github.com/karpathy/makemore , MIT);
the character-level GPT part follows gpt.py from karpathy/ng-video-lecture (https://github.com/karpathy/ng-video-lecture , MIT).
torch is imported only inside functions, so this module can be imported without torch installed.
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
        return report(name, False, tr(f"数值不是有限数（{v}）", f"the value is not finite ({v})"), hint)
    return report(name, lo <= v <= hi, tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}",
                                          f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


def _charsets():
    """The character sets of the two corpora: Tiny Shakespeare (65 characters) and names.txt (26 letters + '.' = 27)."""
    from .. import data
    shakespeare = sorted(set(data.load_shakespeare()))
    names = ["."] + sorted(set("".join(data.load_baby_names())))
    return {"Tiny Shakespeare": shakespeare, tr("names.txt（含 '.'）", "names.txt (with '.')"): names}


# ---------- Character-level tokenization ----------
def stoi_itos(stoi, itos):
    """stoi: character → integer; itos: integer → character. They are inverses, numbered consecutively from 0, in sorted order."""
    name = "stoi / itos"
    if not isinstance(stoi, dict) or not isinstance(itos, dict):
        return report(name, False, tr("stoi 和 itos 都应是 dict", "stoi and itos should both be dicts"),
                      tr("stoi = {ch: i for i, ch in enumerate(chars)}；itos = {i: ch for i, ch in enumerate(chars)}",
                         "stoi = {ch: i for i, ch in enumerate(chars)}; itos = {i: ch for i, ch in enumerate(chars)}"))
    if sorted(stoi.values()) != list(range(len(stoi))):
        return report(name, False, tr(f"stoi 的编号应是 0 到 {len(stoi) - 1} 的连续整数",
                                      f"the numbers in stoi should be the consecutive integers 0 to {len(stoi) - 1}"))
    if any(itos.get(i) != ch for ch, i in stoi.items()) or len(itos) != len(stoi):
        return report(name, False, tr("itos 不是 stoi 的逆映射", "itos is not the inverse of stoi"),
                      tr("对每个 ch：itos[stoi[ch]] == ch", "for every ch: itos[stoi[ch]] == ch"))
    for corpus, chars in _charsets().items():
        if set(stoi) == set(chars):
            if [itos[i] for i in range(len(itos))] != chars:
                return report(name, False, tr(f"字符集是 {corpus} 的，但编号顺序不是 sorted 顺序",
                                              f"the character set is {corpus}'s, but the numbering isn't in sorted order"),
                              tr("chars = sorted(set(text))——排好序，编号才可复现",
                                 "chars = sorted(set(text)): sort first, so the numbering is reproducible"))
            return report(name, True)
    return report(name, False, tr(f"字符表有 {len(stoi)} 个字符，与课程语料都对不上",
                                  f"the vocabulary has {len(stoi)} characters, which matches none of the course corpora"),
                  tr("Tiny Shakespeare 应有 65 个字符：chars = sorted(set(text))",
                     "Tiny Shakespeare should have 65 characters: chars = sorted(set(text))"))


def encode_decode(encode, decode):
    """encode: str → list[int]; decode: list[int] → str; decode(encode(s)) == s."""
    name = "encode / decode"
    chars = _charsets()["Tiny Shakespeare"]
    ref = {ch: i for i, ch in enumerate(chars)}
    for s in ["hii there", "First Citizen:\nBefore we proceed any further, hear me speak.", "ROMEO!"]:
        ok, ids = safe_call(name, encode, s)
        if not ok:
            return False
        try:
            ids = [int(i) for i in ids]
        except (TypeError, ValueError):
            return report(name, False, tr("encode 应返回整数列表", "encode should return a list of integers"))
        if ids != [ref[c] for c in s]:
            return report(name, False, tr(f"encode({s[:12]!r}…) 的编号与 sorted 字符表不一致",
                                          f"the numbers from encode({s[:12]!r}…) don't match the sorted vocabulary"),
                          tr("encode = lambda s: [stoi[c] for c in s]；例：encode('hii there') == [46, 47, 47, 1, 58, 46, 43, 56, 43]",
                             "encode = lambda s: [stoi[c] for c in s]; for example, encode('hii there') == [46, 47, 47, 1, 58, 46, 43, 56, 43]"))
        ok, back = safe_call(name, decode, ids)
        if not ok:
            return False
        if back != s:
            return report(name, False, tr(f"decode(encode(s)) 没有还原出原字符串：得到 {str(back)[:20]!r}",
                                          f"decode(encode(s)) didn't give back the original string: got {str(back)[:20]!r}"),
                          "decode = lambda l: ''.join([itos[i] for i in l])")
    return report(name, True)


# ---------- bigram ----------
def uniform_nll(nll, vocab_size=27):
    name = tr(f"均匀分布基线（{vocab_size} 个字符）", f"uniform baseline ({vocab_size} characters)")
    exp = math.log(vocab_size)
    try:
        v = float(nll)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(nll).__name__}",
                                      f"expected a number, got {type(nll).__name__}"))
    return report(name, abs(v - exp) < 1e-3, tr(f"期望 ln({vocab_size}) = {exp:.4f}，实际 {v:.4f}",
                                                f"expected ln({vocab_size}) = {exp:.4f}, got {v:.4f}"),
                  tr(f"每个字符的概率都是 1/{vocab_size}，NLL = −ln(1/{vocab_size}) = ln({vocab_size})",
                     f"every character has probability 1/{vocab_size}, so NLL = −ln(1/{vocab_size}) = ln({vocab_size})"))


def bigram_nll(nll, P=None):
    """The mean NLL of the counting bigram; if P (the 27 × 27 probability matrix) is passed, also check that it is normalized by **row**.

    Why check P separately: the broadcasting bug from forgetting keepdim divides each column by the sum
    of some row, yet on the names data its NLL is mathematically identical to the correct version (every
    name starts and ends with '.', so each character appears as the "previous" character exactly as
    often as it appears as the "next" one). Looking only at the NLL would never catch it."""
    ok = _in_range(tr("计数 bigram 的平均 NLL（names，+1 平滑）", "mean NLL of the counting bigram (names, +1 smoothing)"),
                   nll, 2.425, 2.485,
                   tr("本机实测 2.4546 nats（228,146 个 bigram）。检查：每个名字前后都要加 '.'；"
                      "平滑是 N + 1 再按行归一化；NLL = −mean(log P[a, b])，用自然对数",
                      "Measured locally: 2.4546 nats (228,146 bigrams). Check: add '.' at the start and end of every "
                      "name; smoothing is N + 1, then normalize by row; NLL = −mean(log P[a, b]), with the natural log"))
    if P is None or not ok:
        return ok
    return row_normalized(P)


def row_normalized(P):
    """The bigram probability matrix P[a, b] = P(next = b | current = a): shape 27 × 27, non-negative, each **row** sums to 1."""
    name = tr("bigram 概率矩阵按行归一化", "bigram probability matrix normalized by row")
    try:
        M = np.asarray(P.detach().cpu() if hasattr(P, "detach") else P, dtype=float)
    except (TypeError, ValueError):
        return report(name, False, tr(f"P 应是 27 × 27 的 tensor 或数组，实际是 {type(P).__name__}",
                                      f"P should be a 27 × 27 tensor or array, got {type(P).__name__}"))
    if M.shape != (27, 27):
        return report(name, False, tr(f"P 的形状应为 (27, 27)，实际 {M.shape}",
                                      f"P should have shape (27, 27), got {M.shape}"))
    if not np.all(np.isfinite(M)) or (M < 0).any():
        return report(name, False, tr("P 里有负数或非有限数（nan / inf）",
                                      "P contains negative or non-finite numbers (nan / inf)"),
                      tr("概率必须在 [0, 1] 之间；检查平滑量与除法",
                         "probabilities must be between 0 and 1; check the smoothing and the division"))
    rows, cols = M.sum(axis=1), M.sum(axis=0)
    if np.allclose(rows, 1.0, atol=1e-4):
        return report(name, True)
    if np.allclose(cols, 1.0, atol=1e-4):
        return report(name, False, tr(f"每一列之和是 1，每一行却不是（前 3 行之和 {np.round(rows[:3], 4).tolist()}）",
                                      f"each column sums to 1, but the rows don't (sums of the first 3 rows: "
                                      f"{np.round(rows[:3], 4).tolist()})"),
                      tr("你归一化的方向反了：P[a] 这一行才是\"当前字符为 a 时下一个字符的分布\"。"
                         "回顾讲义里的广播 bug：除数的形状是 (27,) 还是 (27, 1)？",
                         "You normalized in the wrong direction: the row P[a] is \"the distribution of the next "
                         "character when the current character is a\". Recall the broadcasting bug from the lecture: "
                         "is the divisor's shape (27,) or (27, 1)?"))
    return report(name, False, tr(f"每一行之和应为 1，实际前 3 行之和 {np.round(rows[:3], 4).tolist()}",
                                  f"each row should sum to 1; the first 3 rows sum to {np.round(rows[:3], 4).tolist()}"),
                  tr("P = 计数（加平滑后）除以它所在行的行和",
                     "P = the counts (after smoothing) divided by the sum of their row"))


def neural_bigram_nll(nll):
    return _in_range(tr("神经 bigram 的平均 NLL（梯度下降后）", "mean NLL of the neural bigram (after gradient descent)"),
                     nll, 2.45, 2.55,
                     tr("应逼近计数解 2.45：one-hot(xs) @ W → exp → 按行归一化 → 取正确字符的 −log 均值；"
                        "学习率 50、至少 100 步；记得每步 W.grad = None",
                        "It should approach the counting solution, 2.45: one-hot(xs) @ W → exp → normalize by row → "
                        "mean −log of the correct character's probability; learning rate 50, at least 100 steps; "
                        "remember W.grad = None at every step"))


# ---------- get_batch and the causal mask ----------
def get_batch_shapes(fn):
    """The learner's get_batch(data, block_size, batch_size) → (x, y), where y is x shifted by one."""
    import torch
    with torch.random.fork_rng(devices=[]):          # don't disturb the random-number sequence in the learner's notebook
        torch.manual_seed(0)
        return _get_batch_shapes(fn)


def _get_batch_shapes(fn):
    import torch
    name = "get_batch"
    data = torch.arange(1000)
    starts = []
    for block, batch in [(8, 4), (16, 3)]:
        ok, out = safe_call(name, fn, data, block, batch)
        if not ok:
            return False
        if not (isinstance(out, (tuple, list)) and len(out) == 2):
            return report(name, False, tr("应返回两个 tensor：x, y", "should return two tensors: x, y"))
        x, y = out
        if tuple(x.shape) != (batch, block) or tuple(y.shape) != (batch, block):
            return report(name, False,
                          tr(f"block_size={block}, batch_size={batch} 时 x、y 的 shape 都应是 ({batch}, {block})，"
                             f"实际 {tuple(x.shape)} 与 {tuple(y.shape)}",
                             f"with block_size={block}, batch_size={batch}, x and y should both have shape "
                             f"({batch}, {block}), got {tuple(x.shape)} and {tuple(y.shape)}"),
                          tr("torch.stack 把 batch_size 个长度为 block_size 的片段叠成 (B, T)",
                             "torch.stack stacks batch_size chunks of length block_size into (B, T)"))
        x, y = x.cpu(), y.cpu()
        if not torch.equal(x[:, 1:] - x[:, :-1], torch.ones(batch, block - 1, dtype=x.dtype)):
            return report(name, False, tr("x 的每一行应是数据里一段连续的片段 data[i : i + block_size]",
                                          "each row of x should be a contiguous chunk of the data, data[i : i + block_size]"))
        if not torch.equal(y, x + 1):
            return report(name, False, tr("y 应是 x 右移一位：y = data[i + 1 : i + block_size + 1]",
                                          "y should be x shifted by one: y = data[i + 1 : i + block_size + 1]"),
                          tr("语言模型的目标是每个位置的'下一个字符'",
                             "a language model's target at each position is 'the next character'"))
        starts += x[:, 0].tolist()
    if len(set(starts)) == 1:
        return report(name, False, tr("每次取到的片段起点都一样", "every chunk starts at the same position"),
                      tr("起点要随机：ix = torch.randint(len(data) - block_size, (batch_size,))",
                         "the starting points should be random: ix = torch.randint(len(data) - block_size, (batch_size,))"))
    # Data of length 10 with block_size 9: the only valid starting point is 0 (y needs the last element)
    tiny = torch.arange(10)
    bound_hint = tr("起点的范围应是 torch.randint(len(data) - block_size, (batch_size,))，保证 y 不越界",
                    "the starting points should come from torch.randint(len(data) - block_size, (batch_size,)), "
                    "so y stays within the data")
    for _ in range(20):
        try:
            x, y = fn(tiny, 9, 4)
        except Exception as e:  # noqa: BLE001
            return report(name, False, tr(f"数据很短时出错 {type(e).__name__}: {e}",
                                          f"error with very short data: {type(e).__name__}: {e}"), bound_hint)
        if not (torch.equal(x.cpu(), torch.arange(9).expand(4, 9))
                and torch.equal(y.cpu(), torch.arange(1, 10).expand(4, 9))):
            return report(name, False, tr("起点越界：片段读到了数据末尾之外",
                                          "starting point out of range: a chunk reads past the end of the data"),
                          bound_hint)
    return report(name, True)


def causal_mask(mask):
    """A T×T lower-triangular matrix: mask[i, j] = 1 if and only if j ≤ i (a position sees only the past and itself)."""
    name = tr("因果掩码", "causal mask")
    try:
        m = np.asarray(mask.detach().cpu() if hasattr(mask, "detach") else mask, dtype=float)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入一个 T×T 的矩阵（tensor 或数组）", "pass a T×T matrix (tensor or array)"))
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 2:
        return report(name, False, tr(f"应是方阵 (T, T)，实际 shape {m.shape}",
                                      f"should be a square matrix (T, T), got shape {m.shape}"))
    exp = np.tril(np.ones_like(m))
    if np.array_equal(m, exp):
        return report(name, True)
    if np.array_equal(m, np.triu(np.ones_like(m))):
        return report(name, False, tr("方向反了：这是上三角", "wrong direction: this is upper-triangular"),
                      tr("torch.tril(torch.ones(T, T))——第 i 行只保留前 i+1 个位置",
                         "torch.tril(torch.ones(T, T)): row i keeps only the first i+1 positions"))
    if np.array_equal(m, np.triu(np.ones_like(m), 1)):
        return report(name, False, tr("这是'要遮住的位置'（严格上三角）",
                                      "this is 'the positions to mask out' (strictly upper-triangular)"),
                      tr("按课程约定传入保留位置：torch.tril(torch.ones(T, T))",
                         "by the course convention, pass the positions to keep: torch.tril(torch.ones(T, T))"))
    return report(name, False, tr("不是下三角的 0/1 矩阵", "not a lower-triangular 0/1 matrix"),
                  "torch.tril(torch.ones(T, T))")


# ---------- Character-level GPT ----------
def tiny_gpt_val_loss(loss):
    return _in_range(tr("tiny GPT 验证集 loss（Tiny Shakespeare，CPU 配置 2000 步）",
                        "tiny GPT validation loss (Tiny Shakespeare, CPU configuration, 2000 steps)"),
                     loss, 1.73, 1.89,
                     tr("本机实测 1.80–1.82（4 个种子，gpt.py 的 N(0, 0.02) 初始化）。"
                        "基线阶梯：uniform 4.174 → bigram 2.482 → tiny GPT ≈ 1.81。"
                        "明显偏高时检查：位置 embedding 是否加上；因果 mask 是否用 tril；学习率是否为 1e-3；"
                        "是否调用了 self.apply(self._init_weights)",
                        "Measured locally: 1.80–1.82 (4 seeds, gpt.py's N(0, 0.02) initialization). "
                        "Baseline ladder: uniform 4.174 → bigram 2.482 → tiny GPT ≈ 1.81. "
                        "If yours is clearly higher, check: the position embeddings are added; the causal mask uses "
                        "tril; the learning rate is 1e-3; you called self.apply(self._init_weights)"))


def ablation_results(results):
    """Structure check: {condition name: validation losses of [seed 1, seed 2, seed 3]}, at least two conditions with at least 3 seeds each."""
    name = tr("消融结果的结构", "structure of the ablation results")
    if not isinstance(results, dict) or len(results) < 2:
        return report(name, False, tr("应是一个 dict，至少两个条件（如 {'with PE': [...], 'no PE': [...]}）",
                                      "should be a dict with at least two conditions "
                                      "(e.g. {'with PE': [...], 'no PE': [...]})"))
    for cond, vals in results.items():
        try:
            arr = np.asarray(list(vals), dtype=float)
        except (TypeError, ValueError):
            return report(name, False, tr(f"条件 {cond!r} 的值应是一组数（每个种子一个验证 loss）",
                                          f"the value for condition {cond!r} should be a list of numbers "
                                          f"(one validation loss per seed)"))
        if arr.size < 3:
            return report(name, False, tr(f"条件 {cond!r} 只有 {arr.size} 个结果，至少需要 3 个种子",
                                          f"condition {cond!r} has only {arr.size} results; you need at least 3 seeds"))
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0) or np.any(arr > 6):
            return report(name, False, tr(f"条件 {cond!r} 的值不像验证 loss（应是 0–6 之间的有限数）：{arr.round(4).tolist()}",
                                          f"the values for condition {cond!r} don't look like validation losses "
                                          f"(they should be finite numbers between 0 and 6): {arr.round(4).tolist()}"))
        if np.ptp(arr) == 0:
            return report(name, False, tr(f"条件 {cond!r} 的 {arr.size} 个种子结果完全相同",
                                          f"the {arr.size} seed results for condition {cond!r} are all identical"),
                          tr("每次训练前要用不同的种子 experiments.set_seed(seed)，否则等于只跑了一次",
                             "set a different seed with experiments.set_seed(seed) before each training run; "
                             "otherwise it's the same as running once"))
    return report(name, True)


def novelty(frac):
    """The fraction (0–1) of generated names that are not in the training set."""
    name = tr("生成名字的新颖度", "novelty of the generated names")
    try:
        v = float(frac)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个比例（0–1 之间的数），实际是 {type(frac).__name__}",
                                      f"pass a fraction (a number between 0 and 1), got {type(frac).__name__}"))
    if not np.isfinite(v) or v < 0 or v > 1:
        return report(name, False, tr(f"比例应在 0 到 1 之间，实际 {v}", f"the fraction should be between 0 and 1, got {v}"),
                      tr("传入的是比例（如 0.6），不是百分数或个数：np.mean([n not in train_set for n in generated])",
                         "pass a fraction (e.g. 0.6), not a percentage or a count: "
                         "np.mean([n not in train_set for n in generated])"))
    if v == 0:
        return report(name, False, tr("新颖度为 0：生成的名字全部出现在训练集里",
                                      "novelty is 0: every generated name appears in the training set"),
                      tr("检查是否把训练集样本当成了生成结果；或比较时用错了集合",
                         "check whether you used training-set samples as the generated results, "
                         "or compared against the wrong set"))
    return report(name, True)
