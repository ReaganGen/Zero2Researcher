"""Week 11 self-checks. Usage: from zero2researcher.checks import week11 as ck; ck.scaled_dot_product(scaled_dot_product)

For function/class exercises, pass the function or class itself (no parentheses), e.g.
ck.multihead_shapes(MultiheadAttention); the other checks take the number you computed.

The reference implementation follows UvA DL Tutorial 6 "Transformers and Multi-Head Attention"
(Phillip Lippe, MIT License, https://github.com/phlippe/uvadlc_notebooks ):
scaled_dot_product returns two results, (values, attention); in the mask, 1/True = keep and
0/False = mask out (the same convention as the boolean attn_mask of
torch.nn.functional.scaled_dot_product_attention).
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


# ---------- Reference implementation (UvA Tutorial 6's scaled_dot_product, masking with -inf) ----------
def _ref_sdp(q, k, v, mask=None):
    import torch
    d_k = q.size(-1)
    logits = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        logits = logits.masked_fill(mask == 0, float("-inf"))
    attention = torch.softmax(logits, dim=-1)
    return attention @ v, attention


def _sdp_cases():
    """(description, q, k, v, mask): no mask / causal mask / padding mask, covering 3-D and 4-D inputs."""
    import torch
    g = torch.Generator().manual_seed(0)
    q3, k3, v3 = (torch.randn(2, 4, 8, generator=g) for _ in range(3))
    q4, k4, v4 = (torch.randn(2, 3, 5, 4, generator=g) for _ in range(3))
    causal = torch.tril(torch.ones(5, 5, dtype=torch.bool))                  # (T, T)
    keep = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    padding = keep[:, None, None, :]                                          # (B, 1, 1, T)
    return [(tr("无 mask，输入 (B, T, d)", "no mask, input (B, T, d)"), q3, k3, v3, None),
            (tr("因果 mask，输入 (B, H, T, d)", "causal mask, input (B, H, T, d)"), q4, k4, v4, causal),
            ("padding mask (B, 1, 1, T)", q4, k4, v4, padding)]


def _sdp_hint(fn_values, q, k, v, mask):
    """Guess the most likely mistake and give a targeted hint."""
    import torch
    d_k = q.size(-1)
    raw = q @ k.transpose(-2, -1)
    m = (lambda t: t) if mask is None else (lambda t: t.masked_fill(mask == 0, float("-inf")))
    guesses = [
        (torch.softmax(m(raw), -1) @ v,
         tr("看起来忘了缩放：点积要先除以 √d_k（d_k 是 q、k 最后一维的长度）再进 softmax",
            "It looks like you forgot to scale: divide the dot products by √d_k (d_k is the size of the last "
            "dimension of q and k) before the softmax")),
        (torch.softmax(m(raw / d_k), -1) @ v, tr("除的是 d_k 而不是 √d_k", "You divided by d_k instead of √d_k")),
        (torch.softmax(m(raw / math.sqrt(d_k)), -2) @ v,
         tr("softmax 的维度错了：应在最后一维（dim=-1，对每个 query 在所有 key 上归一化）",
            "The softmax is over the wrong dimension: it should be the last one (dim=-1, normalizing over "
            "all keys for each query)")),
    ]
    if mask is not None:
        inv = (raw / math.sqrt(d_k)).masked_fill(mask != 0, float("-inf"))
        guesses.append((torch.softmax(inv, -1) @ v,
                        tr("mask 的约定反了：1/True 表示保留，应 masked_fill(mask == 0, -inf)",
                           "The mask convention is reversed: 1/True means keep, so use masked_fill(mask == 0, -inf)")))
        guesses.append((torch.softmax(raw / math.sqrt(d_k), -1) @ v,
                        tr("mask 没有生效：在 softmax 之前用 masked_fill 把 mask == 0 的位置填成 -inf",
                           "The mask has no effect: before the softmax, use masked_fill to set the positions "
                           "where mask == 0 to -inf")))
    for cand, hint in guesses:
        if cand.shape == fn_values.shape and torch.allclose(cand, fn_values, atol=1e-5):
            return hint
    return tr("对照公式 softmax(QKᵀ/√d_k)·V 逐行检查；用小例子 print 中间的 logits 和 attention",
              "Check line by line against the formula softmax(QKᵀ/√d_k)·V; with a small example, print the "
              "intermediate logits and attention")


def scaled_dot_product(fn):
    """The learner's scaled_dot_product(q, k, v, mask=None) → (values, attention)."""
    import torch
    import torch.nn.functional as F
    name = "scaled_dot_product"
    for desc, q, k, v, mask in _sdp_cases():
        ok, out = safe_call(name, fn, q, k, v, mask)
        if not ok:
            return False
        if not (isinstance(out, (tuple, list)) and len(out) == 2):
            return report(name, False,
                          tr(f"[{desc}] 应返回两个结果 (values, attention)，实际是 {type(out).__name__}",
                             f"[{desc}] should return two results (values, attention), got {type(out).__name__}"),
                          tr("照 UvA 的写法最后一行 return values, attention",
                             "Following UvA, the last line is return values, attention"))
        values, attention = out
        ref_v, ref_a = _ref_sdp(q, k, v, mask)
        if not (isinstance(values, torch.Tensor) and isinstance(attention, torch.Tensor)):
            return report(name, False, tr(f"[{desc}] values 与 attention 都应是 torch.Tensor",
                                          f"[{desc}] values and attention should both be torch.Tensor"))
        if tuple(attention.shape) != tuple(ref_a.shape):
            return report(name, False,
                          tr(f"[{desc}] attention 的 shape 应为 {tuple(ref_a.shape)}，实际 {tuple(attention.shape)}",
                             f"[{desc}] attention should have shape {tuple(ref_a.shape)}, got {tuple(attention.shape)}"),
                          tr("q @ k.transpose(-2, -1) 得到 (…, T_q, T_k)；转置的是最后两维",
                             "q @ k.transpose(-2, -1) gives (…, T_q, T_k); transpose the last two dimensions"))
        if tuple(values.shape) != tuple(ref_v.shape):
            return report(name, False,
                          tr(f"[{desc}] values 的 shape 应为 {tuple(ref_v.shape)}，实际 {tuple(values.shape)}",
                             f"[{desc}] values should have shape {tuple(ref_v.shape)}, got {tuple(values.shape)}"))
        if not torch.allclose(values.float(), ref_v, atol=1e-5):
            return report(name, False, tr(f"[{desc}] 输出与参考实现不一致",
                                          f"[{desc}] the output doesn't match the reference implementation"),
                          _sdp_hint(values.float(), q, k, v, mask))
        if not torch.allclose(attention.float(), ref_a, atol=1e-5):
            return report(name, False, tr(f"[{desc}] values 对了但返回的 attention 不对",
                                          f"[{desc}] values are right, but the returned attention is wrong"),
                          tr("attention 是 softmax 之后、乘 v 之前的那个矩阵",
                             "attention is the matrix after the softmax and before multiplying by v"))
        # Second comparison: PyTorch's built-in implementation (same mask convention)
        torch_v = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else mask.bool())
        if not torch.allclose(values.float(), torch_v, atol=1e-5):
            return report(name, False, tr(f"[{desc}] 与 F.scaled_dot_product_attention 不一致",
                                          f"[{desc}] doesn't match F.scaled_dot_product_attention"))
    return report(name, True)


def masked_softmax(fn):
    """The learner's masked_softmax(scores, mask): in the mask, 1 = keep and 0 = mask out; masked positions must get probability exactly 0."""
    import torch
    name = "masked_softmax"
    scores = torch.tensor([[2.0, 1.0, 0.5, -1.0], [0.3, 0.3, 4.0, 1.0], [1.0, 2.0, 3.0, 4.0]])
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 1, 0]])
    ref = torch.softmax(scores.masked_fill(mask == 0, float("-inf")), dim=-1)
    for m in (mask, mask.bool()):
        ok, out = safe_call(name, fn, scores.clone(), m)
        if not ok:
            return False
        if not isinstance(out, torch.Tensor) or tuple(out.shape) != (3, 4):
            return report(name, False, tr("应返回与 scores 同 shape (3, 4) 的 tensor",
                                          "should return a tensor with the same shape as scores, (3, 4)"))
        out = out.float()
        if torch.isnan(out).any():
            return report(name, False, tr("结果里有 NaN", "the result contains NaN"),
                          tr("只有整行都被遮住时才会出现 NaN；检查 mask 的方向是否反了",
                             "NaN appears only when a whole row is masked out; check whether your mask is reversed"))
        if (out[m == 0].abs() > 1e-7).any():
            return report(name, False, tr("被遮住的位置概率不是 0", "masked positions don't have probability 0"),
                          tr("被遮住的位置要在 softmax **之前**变成 −∞（e^(−∞) = 0）；"
                             "填 0 不行——e⁰ = 1，被遮住的位置仍会分到概率",
                             "Masked positions must become −∞ **before** the softmax (e^(−∞) = 0). "
                             "Filling them with 0 doesn't work: e⁰ = 1, so masked positions still get some probability"))
        if not torch.allclose(out.sum(-1), torch.ones(3), atol=1e-5):
            return report(name, False, tr("每一行的概率之和不是 1", "the probabilities in each row don't sum to 1"),
                          tr("先 softmax 再乘 mask 会让每行不再归一——顺序应该是先遮、再 softmax",
                             "Doing the softmax first and then multiplying by the mask breaks the normalization. "
                             "The order should be: mask first, then softmax"))
        if not torch.allclose(out, ref, atol=1e-6):
            return report(name, False, tr("数值与参考实现不一致", "the values don't match the reference implementation"),
                          tr("softmax 要沿最后一维（dim=-1）", "the softmax should be along the last dimension (dim=-1)"))
    return report(name, True)


def hand_attention(weights, out):
    """Exercise E1: the attention weights (3 numbers) and output vector (2 numbers) of token 2."""
    name = tr("手算注意力（token 2）", "attention by hand (token 2)")
    Q = np.array([[0, 1, 0, 1], [2, 0, 2, 0], [1, 0, 0, 1]], dtype=float)
    K = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=float)
    V = np.array([[2, 0], [0, 2], [1, 1]], dtype=float)
    s = Q[1] @ K.T / 2.0
    w = np.exp(s) / np.exp(s).sum()
    o = w @ V
    try:
        wv = np.asarray(weights, dtype=float).ravel()
        ov = np.asarray(out, dtype=float).ravel()
    except (TypeError, ValueError):
        return report(name, False, tr("weights 应是 3 个数、out 应是 2 个数",
                                      "weights should be 3 numbers and out should be 2 numbers"))
    if wv.shape != (3,) or ov.shape != (2,):
        return report(name, False, tr(f"weights 应有 3 个数、out 应有 2 个数，实际 {wv.size} 和 {ov.size}",
                                      f"weights should have 3 numbers and out 2 numbers, got {wv.size} and {ov.size}"))
    if not np.allclose(wv, w, atol=2e-3):
        unscaled = np.exp(Q[1] @ K.T) / np.exp(Q[1] @ K.T).sum()
        hint = (tr("看起来没除以 √d = 2", "It looks like you didn't divide by √d = 2")
                if np.allclose(wv, unscaled, atol=2e-3)
                else tr("三步：q₂·kⱼ 得分数 [4, 2, 2] → 除以 √4 = 2 → softmax（e 的幂再归一化）",
                        "Three steps: q₂·kⱼ gives the scores [4, 2, 2] → divide by √4 = 2 → softmax "
                        "(exponentiate, then normalize)"))
        return report(name, False, tr(f"权重应约为 {np.round(w, 3).tolist()}，实际 {np.round(wv, 3).tolist()}",
                                      f"the weights should be about {np.round(w, 3).tolist()}, got {np.round(wv, 3).tolist()}"),
                      hint)
    if not np.allclose(ov, o, atol=2e-3):
        return report(name, False, tr(f"输出应约为 {np.round(o, 3).tolist()}，实际 {np.round(ov, 3).tolist()}",
                                      f"the output should be about {np.round(o, 3).tolist()}, got {np.round(ov, 3).tolist()}"),
                      tr("输出 = Σⱼ wⱼ·vⱼ：用三个权重对 V 的三行做加权平均",
                         "output = Σⱼ wⱼ·vⱼ: a weighted average of the three rows of V, using the three weights"))
    return report(name, True)


def unscaled_std(std):
    return _in_range(tr("未缩放点积的标准差（d = 256）", "standard deviation of unscaled dot products (d = 256)"),
                     std, 15.0, 17.0,
                     tr("q、k 各分量独立、均值 0、方差 1 时，q·k 是 256 项之和，方差 = 256、标准差 = √256 = 16"
                        "（Vaswani et al. 2017 §3.2.1 脚注）。确认用的是 torch.randn 且没有除以 √d",
                        "When the components of q and k are independent with mean 0 and variance 1, q·k is a sum of "
                        "256 terms, so its variance = 256 and its standard deviation = √256 = 16 (Vaswani et al. 2017, "
                        "footnote in §3.2.1). Make sure you used torch.randn and didn't divide by √d"))


# ---------- Multi-head attention ----------
def _ref_mha_from(student, layout, scale="head", permute_in=True, permute_out=True):
    """Recompute the output with the learner module's qkv_proj / o_proj weights. layout='uva' (one [q|k|v] block
    per head) or 'chunk' (split qkv first). The other arguments simulate common mistakes: scale='embed' (scaling
    by √embed_dim, as in the video version of gpt.py), permute_in=False (reshaping straight to (B, H, T, 3d)),
    permute_out=False (not permuting back before merging the heads)."""
    import torch

    def forward(x, mask=None):
        B, T, C = x.shape
        H = student.num_heads
        d = C // H
        qkv = student.qkv_proj(x)
        if layout == "uva":
            qkv = (qkv.reshape(B, T, H, 3 * d).permute(0, 2, 1, 3) if permute_in
                   else qkv.reshape(B, H, T, 3 * d))
            q, k, v = qkv.chunk(3, dim=-1)
        else:
            q, k, v = ((t.reshape(B, T, H, d).permute(0, 2, 1, 3) if permute_in else t.reshape(B, H, T, d))
                       for t in qkv.chunk(3, dim=-1))
        logits = q @ k.transpose(-2, -1) / math.sqrt(d if scale == "head" else C)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        vals = attn @ v
        vals = vals.permute(0, 2, 1, 3).reshape(B, T, C) if permute_out else vals.reshape(B, T, C)
        return student.o_proj(vals), attn
    return forward


def _mha_guesses():
    # A function rather than a module-level list, so the hints follow the current language.
    return [
        (dict(scale="embed"),
         tr("缩放用了 √embed_dim（所有头的总维度 C），应除以 √head_dim：每个头的点积只有 head_dim 项相加，"
            "方差是 head_dim（第 11 周 S2 里\"为什么除以 √d\"的推导）",
            "You scaled by √embed_dim (C, the total dimension of all heads); divide by √head_dim instead. Each "
            "head's dot product sums only head_dim terms, so its variance is head_dim (see the derivation of "
            "\"why divide by √d\" in week 11, S2)")),
        (dict(permute_in=False),
         tr("拆头时直接 reshape 成 (B, H, T, ·) 了：qkv 的内存顺序是 (B, T, ·)，要先 reshape 成 (B, T, H, ·) "
            "再把 H 和 T 两维交换——否则不同 token 的数被混进了同一个头",
            "When splitting the heads you reshaped straight to (B, H, T, ·). qkv is laid out in memory as "
            "(B, T, ·), so first reshape to (B, T, H, ·) and then swap the H and T dimensions. Otherwise numbers "
            "from different tokens get mixed into the same head")),
        (dict(permute_out=False),
         tr("合并多头时没有先把 (B, H, T, d) 换回 (B, T, H, d)：直接 reshape 成 (B, T, C) 会把不同 token 的结果拼在一起",
            "When merging the heads you didn't first swap (B, H, T, d) back to (B, T, H, d). Reshaping straight to "
            "(B, T, C) glues together results from different tokens")),
    ]


def multihead_shapes(cls):
    """The learner's MultiheadAttention(embed_dim, num_heads): forward(x, mask=None, return_attention=False)."""
    import torch
    with torch.random.fork_rng(devices=[]):          # don't disturb the random-number sequence in the learner's notebook
        torch.manual_seed(0)
        return _multihead_shapes(cls)


def _multihead_shapes(cls):
    import torch
    name = "MultiheadAttention"
    try:
        m = cls(16, 4)
    except NotImplementedError:
        return report(name, False, tr("__init__ 还没有实现（仍是 NotImplementedError）",
                                      "__init__ isn't implemented yet (still NotImplementedError)"))
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"构造 MultiheadAttention(16, 4) 时出错 {type(e).__name__}: {e}",
                                      f"error while constructing MultiheadAttention(16, 4): {type(e).__name__}: {e}"),
                      tr("构造参数是 (embed_dim, num_heads)", "the constructor arguments are (embed_dim, num_heads)"))
    m.eval()
    x = torch.randn(2, 5, 16)
    causal = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    try:
        with torch.no_grad():
            out = m(x)
            out2, attn = m(x, mask=causal, return_attention=True)
    except NotImplementedError:
        return report(name, False, tr("forward 还没有实现（仍是 NotImplementedError）",
                                      "forward isn't implemented yet (still NotImplementedError)"))
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"前向时出错 {type(e).__name__}: {e}",
                                      f"error in the forward pass: {type(e).__name__}: {e}"),
                      tr("逐行 print(t.shape)：qkv (B,T,3C) → (B,T,H,3d) → permute 成 (B,H,T,3d) → chunk 成 q,k,v",
                         "print(t.shape) line by line: qkv (B,T,3C) → (B,T,H,3d) → permute to (B,H,T,3d) → "
                         "chunk into q,k,v"))
    if tuple(out.shape) != (2, 5, 16):
        return report(name, False, tr(f"输出 shape 应为 (B, T, C) = (2, 5, 16)，实际 {tuple(out.shape)}",
                                      f"the output shape should be (B, T, C) = (2, 5, 16), got {tuple(out.shape)}"),
                      tr("多头的结果要 permute 回 (B, T, H, d) 再 reshape 成 (B, T, C)，最后过 o_proj",
                         "permute the multi-head result back to (B, T, H, d), reshape it to (B, T, C), "
                         "and finally pass it through o_proj"))
    if tuple(attn.shape) != (2, 4, 5, 5):
        return report(name, False, tr(f"attention 的 shape 应为 (B, H, T, T) = (2, 4, 5, 5)，实际 {tuple(attn.shape)}",
                                      f"attention should have shape (B, H, T, T) = (2, 4, 5, 5), got {tuple(attn.shape)}"))
    if not torch.allclose(attn.sum(-1), torch.ones(2, 4, 5), atol=1e-5):
        return report(name, False, tr("attention 每一行的和应为 1", "each row of attention should sum to 1"))
    if (attn[..., ~causal].abs() > 1e-7).any():
        return report(name, False, tr("传入因果 mask 后，attention 的上三角应全为 0",
                                      "with a causal mask, the upper triangle of attention should be all 0"),
                      tr("mask 要原样传给 scaled_dot_product（(T,T) 会自动广播到 (B,H,T,T)）",
                         "pass the mask unchanged to scaled_dot_product ((T,T) broadcasts to (B,H,T,T) automatically)"))
    if not (hasattr(m, "qkv_proj") and hasattr(m, "o_proj") and hasattr(m, "num_heads")):
        print(tr("   注意：没有找到 qkv_proj / o_proj / num_heads 这几个属性（例如用了三个独立的 Linear），"
                 "下面只做了形状、行和与因果掩码的检查，没有做数值对照。照 UvA 的命名写，才能得到完整检查。",
                 "   Note: the attributes qkv_proj / o_proj / num_heads weren't found (for example, you used three "
                 "separate Linear layers), so only the shapes, row sums, and causal mask were checked, not the values. "
                 "Use UvA's names to get the full check."))
        return report(name, True)

    def _matches(**kw):
        for layout in ("uva", "chunk"):
            try:
                with torch.no_grad():
                    ref_out, ref_attn = _ref_mha_from(m, layout, **kw)(x, causal)
            except Exception:  # noqa: BLE001
                continue
            if torch.allclose(out2, ref_out, atol=1e-5) and torch.allclose(attn, ref_attn, atol=1e-5):
                return True
        return False

    if _matches():
        return report(name, True)
    hint = next((h for kw, h in _mha_guesses() if _matches(**kw)),
                tr("逐行 print 形状并对照 UvA：qkv (B,T,3C) → (B,T,H,3d) → 交换 H 与 T → chunk 成 q,k,v → "
                   "注意力 → 换回 (B,T,H,d) → reshape (B,T,C) → o_proj；也检查 mask 是否传进了 scaled_dot_product",
                   "Print the shapes line by line and compare with UvA: qkv (B,T,3C) → (B,T,H,3d) → swap H and T → "
                   "chunk into q,k,v → attention → swap back to (B,T,H,d) → reshape (B,T,C) → o_proj. Also check "
                   "that the mask is passed into scaled_dot_product"))
    return report(name, False, tr("shape 都对，但数值与按同一组权重重算的结果不一致",
                                  "the shapes are all right, but the values don't match a recomputation with the same weights"),
                  hint)


# ---------- Positional encoding and permutation equivariance ----------
def permutation_equivariance(diff_without_pe, diff_with_pe):
    """Two numbers: max|f(x[perm]) - f(x)[perm]| after shuffling the input order, measured without / with positional encoding."""
    name = tr("置换等变性验证", "permutation equivariance test")
    try:
        a, b = float(diff_without_pe), float(diff_with_pe)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：无位置编码时的最大差异、有位置编码时的最大差异",
                                      "pass two numbers: the max difference without positional encoding, "
                                      "and the max difference with it"))
    if not (np.isfinite(a) and np.isfinite(b)):
        return report(name, False, tr("差异不是有限数", "the differences are not finite"))
    if a > 1e-4:
        return report(name, False, tr(f"无位置编码时差异应≈0（浮点误差 < 1e-4），实际 {a:.2e}",
                                      f"without positional encoding the difference should be ≈0 "
                                      f"(floating-point error < 1e-4), got {a:.2e}"),
                      tr("比较的是 f(x[:, perm]) 和 f(x)[:, perm]——输出也要按同一个 perm 重排；"
                         "并且要 model.eval()（dropout 会引入随机差异）",
                         "Compare f(x[:, perm]) with f(x)[:, perm]: the output must be reordered by the same perm. "
                         "Also call model.eval() (dropout introduces random differences)"))
    if b < 1e-3:
        return report(name, False, tr(f"加上位置编码后差异应明显 > 0，实际 {b:.2e}",
                                      f"with positional encoding the difference should be clearly > 0, got {b:.2e}"),
                      tr("位置编码要加在打乱**之后**的输入上：f(PE(x[:, perm]))，"
                         "而不是先加 PE 再打乱（那样位置信息跟着 token 一起被搬走了）",
                         "Add the positional encoding to the input **after** shuffling: f(PE(x[:, perm])), "
                         "not PE first and then shuffle (that way the position information moves along with the tokens)"))
    return report(name, True)


# ---------- Sequence reversal ----------
def reversal_accuracy_with_pe(acc):
    return _in_range(tr("序列反转（有位置编码）测试准确率", "sequence reversal (with positional encoding) test accuracy"),
                     acc, 0.95, 1.0,
                     tr("UvA 同一设定可到 100%。检查：标签是 x.flip(1)；损失要把 (B, T, 10) 拉平成 (B*T, 10)；"
                        "位置编码确实加在了 embedding 上；训练至少 3 个 epoch",
                        "UvA reaches 100% in the same setup. Check: the labels are x.flip(1); the loss flattens "
                        "(B, T, 10) to (B*T, 10); the positional encoding really is added to the embeddings; "
                        "you train for at least 3 epochs"))


def reversal_accuracy_without_pe(acc):
    return _in_range(tr("序列反转（无位置编码）测试准确率", "sequence reversal (without positional encoding) test accuracy"),
                     acc, 0.18, 0.30,
                     tr("无位置编码时模型对位置是置换等变的，最多只能猜'除了自己以外出现最多的数字'，"
                        "理论上限约 0.24（本机实测 0.241；'永远猜整串的众数'约 0.237）。若接近 1.0，说明位置信息还在（检查 use_pe 开关）；"
                        "若接近 0.10，说明模型没学到东西",
                        "Without positional encoding the model is permutation-equivariant, so the best it can do is "
                        "guess 'the most frequent digit other than itself'. The theoretical ceiling is about 0.24 "
                        "(measured locally: 0.241; 'always guess the mode of the whole sequence' gives about 0.237). "
                        "If you're close to 1.0, position information is still getting in (check the use_pe switch); "
                        "if you're close to 0.10, the model didn't learn anything"))


# ---------- IMDB ----------
def imdb_transformer_accuracy(acc):
    return _in_range(tr("IMDB 小 Transformer 测试准确率", "IMDB small Transformer test accuracy"),
                     acc, 0.74, 0.86,
                     tr("本机实测 2 层 / 2 头 / d_model 64、8 个 epoch 约 0.80–0.82（3 个种子）。"
                        "明显偏低时检查：mean-pool 是否按 padding mask 只平均真实 token；"
                        "注意力的 padding mask 形状是否为 (B, 1, 1, T)；是否在 eval 时调用了 model.eval()",
                        "Measured locally: 2 layers / 2 heads / d_model 64, 8 epochs give about 0.80–0.82 (3 seeds). "
                        "If yours is clearly lower, check: the mean-pool uses the padding mask to average only the "
                        "real tokens; the attention padding mask has shape (B, 1, 1, T); you called model.eval() "
                        "for evaluation"))
