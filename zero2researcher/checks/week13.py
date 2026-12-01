"""Week 13 self-checks. Usage: from zero2researcher.checks import week13 as ck; ck.normalized_adjacency(normalized_adjacency)

For function/class exercises, pass the function or class itself (no parentheses), e.g. ck.gcn_layer(GCNLayer), ck.mean_pool(mean_pool);
for the other checks, pass the numbers you computed. Results that depend on training randomness are checked against
reasonable ranges (based on local measurements plus a margin).

Reference implementation: the GCN propagation rule follows the renormalization trick of Kipf & Welling,
ICLR 2017 (arXiv:1609.02907), Eq. 8: Â = D̃^{-1/2} (A + I) D̃^{-1/2}; one layer is H' = Â H W (activation outside the layer).
torch is imported only inside functions, so this module can be imported without torch installed.
"""
import numpy as np

from .. import tr
from . import report, safe_call

GCN_DEPTHS = (1, 2, 4, 8)
N_SEEDS = 3
CORA = {"n_nodes": 2708, "n_features": 1433, "n_classes": 7}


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


def _np(x):
    """torch tensor / numpy array / nested list -> float64 numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


# ---------- Reference implementation and test graphs ----------
def _ref_normalized_adjacency(A):
    A = _np(A)
    A_tilde = A + np.eye(len(A))
    d_inv_sqrt = 1.0 / np.sqrt(A_tilde.sum(axis=1))
    return d_inv_sqrt[:, None] * A_tilde * d_inv_sqrt[None, :]


def _test_graphs():
    """A few small undirected graphs (dense 0/1 adjacency matrices): a path, a star, and a triangle plus an isolated node."""
    path = np.zeros((4, 4))
    for i in range(3):
        path[i, i + 1] = path[i + 1, i] = 1
    star = np.zeros((5, 5))
    star[0, 1:] = star[1:, 0] = 1
    tri_iso = np.zeros((4, 4))
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        tri_iso[i, j] = tri_iso[j, i] = 1          # node 3 is isolated (degree 0)
    return [path, star, tri_iso]


def _random_graph(n, p, seed):
    rng = np.random.default_rng(seed)
    upper = np.triu((rng.random((n, n)) < p).astype(float), k=1)
    return upper + upper.T


# ---------- S1 · Message passing ----------
def message_passing(fn):
    """fn(A, X, v): A is an (n, n) dense 0/1 adjacency matrix, X the (n, d) node features; returns the **mean of the neighbors' features** of node v, shape (d,)."""
    import torch
    name = tr("单个节点的消息传递（邻居平均）", "Message passing for one node (neighbor mean)")
    rng = np.random.default_rng(0)
    cases = [(_test_graphs()[0], 1), (_test_graphs()[1], 0), (_test_graphs()[1], 3),
             (_random_graph(8, 0.4, 1), 5)]
    for A_np, v in cases:
        X_np = rng.normal(size=(len(A_np), 3)).round(2)
        A, X = torch.tensor(A_np, dtype=torch.float32), torch.tensor(X_np, dtype=torch.float32)
        A_before = A.clone()
        ok, got = safe_call(name, fn, A, X, v)
        if not ok:
            return False
        try:
            got = _np(got).reshape(-1)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个长度为 d 的向量，实际是 {type(got).__name__}",
                                          f"expected a vector of length d, got {type(got).__name__}"))
        if not torch.equal(A, A_before):
            return report(name, False, tr("函数改动了传进来的邻接矩阵 A",
                                          "the function modified the adjacency matrix A that was passed in"),
                          tr("不要在原地修改 A（例如 A[v, v] = 1）；需要时先 A.clone()",
                             "don't modify A in place (e.g. A[v, v] = 1); if you need to, call A.clone() first"))
        nbrs = np.flatnonzero(A_np[v])
        want = X_np[nbrs].mean(axis=0)
        if got.shape != want.shape:
            return report(name, False, tr(f"返回的向量长度应为 d = {want.size}，实际 {got.size}",
                                          f"the returned vector should have length d = {want.size}, got {got.size}"),
                          tr("对邻居那几行取平均时，要沿“节点”那一维（第 0 维）求平均，保留特征维",
                             "when you average the neighbors' rows, average along the node dimension (dim 0) "
                             "and keep the feature dimension"))
        if np.allclose(got, want, atol=1e-5):
            continue
        if np.allclose(got, X_np[nbrs].sum(axis=0), atol=1e-5):
            hint = tr("你返回的是邻居特征的**和**；题目要的是平均（再除以邻居个数）",
                      "you returned the **sum** of the neighbors' features; the exercise asks for the mean "
                      "(divide by the number of neighbors)")
        elif np.allclose(got, X_np[np.append(nbrs, v)].mean(axis=0), atol=1e-5):
            hint = tr("你把节点 v 自己也算进去了；这里只平均**邻居**（自环留到 Â 再加）",
                      "you included node v itself; here you average only the **neighbors** "
                      "(the self-loop comes later, in Â)")
        elif np.allclose(got, X_np.mean(axis=0), atol=1e-5):
            hint = tr("你对所有节点取了平均；邻居只是 A 的第 v 行里等于 1 的那些位置",
                      "you averaged over all nodes; the neighbors are only the positions in row v of A that equal 1")
        else:
            hint = tr("先从 A 的第 v 行找出邻居的下标，再取出这些邻居的特征行求平均（不含 v 自己）",
                      "first find the neighbors' indices in row v of A, then take those neighbors' feature rows "
                      "and average them (without v itself)")
        return report(name, False, tr(f"节点 {v} 的结果与参考不一致：期望 {np.round(want, 4)}，实际 {np.round(got, 4)}",
                                      f"node {v} doesn't match the reference: expected {np.round(want, 4)}, "
                                      f"got {np.round(got, 4)}"),
                      hint)
    return report(name, True)


def _adjacency_hint(A, got):
    """Diagnose common mistakes; A and the learner's result are both numpy."""
    n = len(A)
    deg = A.sum(axis=1)
    with np.errstate(divide="ignore"):
        d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    A_tilde = A + np.eye(n)
    if not np.all(np.isfinite(got)):
        return tr("结果里有 inf / nan：通常是对整个矩阵 D̃ 取了 -1/2 次方（非对角的 0 变成 inf），"
                  "或者忘了加自环、孤立节点的度为 0。应该先算度**向量**、对向量取 -1/2 次方，"
                  "再把它放到对角线上",
                  "the result contains inf / nan: usually you raised the whole matrix D̃ to the power -1/2 "
                  "(the off-diagonal zeros become inf), or you forgot the self-loops and an isolated node has "
                  "degree 0. Compute the degree **vector** first, raise the vector to the power -1/2, "
                  "then put it on the diagonal")
    if np.allclose(got, d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :], atol=1e-6):
        return tr("看起来忘了加自环：先给 A 加上单位矩阵得到 Ã，度也要按 Ã 算",
                  "looks like you forgot the self-loops: add the identity matrix to A to get Ã, "
                  "and compute the degrees from Ã too")
    if np.allclose(got, A_tilde / A_tilde.sum(axis=1, keepdims=True), atol=1e-6):
        return tr("这是行归一化 D̃^{-1} Ã（均值聚合）；GCN 用对称归一化 D̃^{-1/2} Ã D̃^{-1/2}",
                  "this is row normalization D̃^{-1} Ã (mean aggregation); GCN uses the symmetric "
                  "normalization D̃^{-1/2} Ã D̃^{-1/2}")
    if np.allclose(got, A_tilde, atol=1e-6):
        return tr("只加了自环，还没有做归一化：两边各乘一次 D̃^{-1/2}",
                  "you added the self-loops but didn't normalize yet: multiply by D̃^{-1/2} on both sides")
    d_tilde = A_tilde.sum(axis=1)
    if np.allclose(got, A_tilde * d_tilde[:, None] ** -0.5 * d_tilde[None, :] ** 0.5, atol=1e-6) or \
            np.allclose(got, A_tilde / np.sqrt(d_tilde.sum()), atol=1e-6):
        return tr("两边的 D̃ 指数要都是 -1/2：Â = D̃^{-1/2} Ã D̃^{-1/2}（不是 D̃^{-1/2} Ã D̃^{1/2}，也不是除以一个总数）",
                  "the exponent of D̃ must be -1/2 on both sides: Â = D̃^{-1/2} Ã D̃^{-1/2} "
                  "(not D̃^{-1/2} Ã D̃^{1/2}, and not division by a single total)")
    return tr("按 Kipf & Welling Eq. 8：Â = D̃^{-1/2} (A + I) D̃^{-1/2}，D̃ 是 A + I 的度矩阵；用 @ 做矩阵乘法",
              "follow Kipf & Welling Eq. 8: Â = D̃^{-1/2} (A + I) D̃^{-1/2}, where D̃ is the degree matrix "
              "of A + I; use @ for matrix multiplication")


def normalized_adjacency(answer, A=None):
    """answer can be the function normalized_adjacency(A) -> Â, or a matrix you already computed (then also pass A=the adjacency matrix)."""
    name = tr("对称归一化邻接矩阵 Â", "Symmetrically normalized adjacency matrix Â")
    if callable(answer):
        import torch
        cases = _test_graphs() + [_random_graph(10, 0.3, 2)]
        if A is not None:
            cases.append(_np(A))
        for A_np in cases:
            At = torch.tensor(A_np, dtype=torch.float32)
            A_before = At.clone()
            ok, got = safe_call(name, answer, At)
            if not ok:
                return False
            if not torch.equal(At, A_before):
                return report(name, False, tr("函数改动了传进来的 A（原地加了自环？）",
                                              "the function modified the A that was passed in "
                                              "(added the self-loops in place?)"),
                              tr("加自环时要得到一个新矩阵，不要用 += 这类原地运算修改传进来的 A",
                                 "adding self-loops should create a new matrix; don't modify the A you were "
                                 "given with an in-place operation like +="))
            try:
                got = _np(got)
            except (TypeError, ValueError):
                return report(name, False, tr(f"应返回一个 (n, n) 矩阵，实际是 {type(got).__name__}",
                                              f"expected an (n, n) matrix, got {type(got).__name__}"))
            if got.shape != A_np.shape:
                return report(name, False, tr(f"形状应为 {A_np.shape}，实际 {got.shape}",
                                              f"the shape should be {A_np.shape}, got {got.shape}"),
                              tr("度矩阵要放到对角线上（torch.diag），再用 @ 做矩阵乘法；不要用 * 逐元素乘一个向量",
                                 "put the degrees on the diagonal (torch.diag), then use @ for matrix "
                                 "multiplication; don't use * to multiply element-wise by a vector"))
            if not np.allclose(got, _ref_normalized_adjacency(A_np), atol=1e-6):
                return report(name, False, tr(f"在一个 {len(A_np)} 个节点的测试图上与参考不一致",
                                              f"doesn't match the reference on a test graph with {len(A_np)} nodes"),
                              _adjacency_hint(A_np, got))
        return report(name, True)
    if A is None:
        return report(name, False, tr("传入矩阵时还要传入它对应的邻接矩阵：ck.normalized_adjacency(A_hat, A=A)",
                                      "when you pass a matrix, also pass its adjacency matrix: "
                                      "ck.normalized_adjacency(A_hat, A=A)"),
                      tr("或者直接传函数本身：ck.normalized_adjacency(normalized_adjacency)",
                         "or pass the function itself: ck.normalized_adjacency(normalized_adjacency)"))
    try:
        A_np, got = _np(A), _np(answer)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入 (n, n) 矩阵（torch 张量或 numpy 数组）",
                                      "expected an (n, n) matrix (a torch tensor or a numpy array)"))
    if got.shape != A_np.shape:
        return report(name, False, tr(f"形状应为 {A_np.shape}，实际 {got.shape}",
                                      f"the shape should be {A_np.shape}, got {got.shape}"))
    if np.allclose(got, _ref_normalized_adjacency(A_np), atol=1e-6):
        return report(name, True)
    return report(name, False, tr("与参考不一致（逐元素误差超过 1e-6）",
                                  "doesn't match the reference (element-wise error above 1e-6)"),
                  _adjacency_hint(A_np, got))


def _find_weights(layer, in_dim, out_dim):
    """Find the single 2-D weight (and the optional bias) in the learner's layer; return (W shaped (in, out), b or None)."""
    mats = [p for p in layer.parameters() if p.dim() == 2]
    vecs = [p for p in layer.parameters() if p.dim() == 1]
    if len(mats) != 1:
        return None
    W = mats[0].detach().double()
    if tuple(W.shape) == (out_dim, in_dim):        # nn.Linear layout: y = x @ W.T
        W = W.T
    elif tuple(W.shape) != (in_dim, out_dim):
        return None
    b = None
    if len(vecs) == 1 and vecs[0].numel() == out_dim:
        b = vecs[0].detach().double()
    elif vecs:
        return None
    return W, b


def gcn_layer(cls):
    """The learner's GCNLayer(in_dim, out_dim): forward(X, A_hat) returns Â X W (a bias is allowed, no activation)."""
    import torch
    name = "GCNLayer"
    torch.manual_seed(0)
    try:
        layer = cls(5, 3)
    except NotImplementedError:
        return report(name, False, tr("__init__ 还没有实现（仍是 NotImplementedError）",
                                      "__init__ is not implemented yet (it still raises NotImplementedError)"))
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"构造 GCNLayer(5, 3) 时出错 {type(e).__name__}: {e}",
                                      f"error while constructing GCNLayer(5, 3): {type(e).__name__}: {e}"),
                      tr("构造参数是 (in_dim, out_dim)；别忘了 super().__init__()",
                         "the constructor arguments are (in_dim, out_dim); don't forget super().__init__()"))
    if not any(True for _ in layer.parameters()):
        return report(name, False, tr("层里没有可训练参数", "the layer has no trainable parameters"),
                      tr("权重要注册成参数：用一个 nn.Linear 子模块，或者包成 nn.Parameter，优化器才找得到它",
                         "the weight must be registered as a parameter (use an nn.Linear submodule, or wrap it "
                         "in nn.Parameter) so that the optimizer can find it"))
    A_np = _random_graph(6, 0.5, 3)
    A_hat = torch.tensor(_ref_normalized_adjacency(A_np), dtype=torch.float32)
    X = torch.randn(6, 5)
    try:
        with torch.no_grad():
            out = layer(X, A_hat)
    except NotImplementedError:
        return report(name, False, tr("forward 还没有实现（仍是 NotImplementedError）",
                                      "forward is not implemented yet (it still raises NotImplementedError)"))
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"前向时出错 {type(e).__name__}: {e}",
                                      f"error in the forward pass: {type(e).__name__}: {e}"),
                      tr("forward 收到 (X, A_hat) 两个参数；先对每个节点做线性变换，再用 Â 在节点之间混合。"
                         "逐行 print(t.shape) 看形状：(n, n) @ (n, out) → (n, out)",
                         "forward receives two arguments, (X, A_hat); first apply the linear map to every node, "
                         "then mix across nodes with Â. Print t.shape line by line to check the shapes: "
                         "(n, n) @ (n, out) → (n, out)"))
    if tuple(out.shape) != (6, 3):
        return report(name, False, tr(f"输入 X (6, 5)、Â (6, 6) 时输出形状应为 (6, 3)，实际 {tuple(out.shape)}",
                                      f"with input X (6, 5) and Â (6, 6) the output shape should be (6, 3), "
                                      f"got {tuple(out.shape)}"),
                      tr("每一行是一个节点：(n, in) @ (in, out) 得 (n, out)，再 Â (n, n) @ 它",
                         "each row is a node: (n, in) @ (in, out) gives (n, out), then Â (n, n) @ that"))
    found = _find_weights(layer, 5, 3)
    if found is not None:
        W, b = found
        Xd, Ad = X.double(), A_hat.double()
        ref = Ad @ Xd @ W + (b if b is not None else 0.0)
        got = out.detach().double()
        # An nn.Linear with a bias, then multiplied by Â on the left (i.e. Â (XW + b)), is also reasonable; accept it too
        ref_alt = Ad @ (Xd @ W + b) if b is not None else ref
        if not (torch.allclose(got, ref, atol=1e-5) or torch.allclose(got, ref_alt, atol=1e-5)):
            if torch.allclose(got, Xd @ W + (b if b is not None else 0.0), atol=1e-5):
                hint = tr("输出等于 X W，没有乘 Â——在邻居之间汇总（消息传递）那一步漏了",
                          "the output equals X W without Â: the step that aggregates over neighbors "
                          "(message passing) is missing")
            elif torch.allclose(got, torch.relu(ref), atol=1e-5) or torch.allclose(got, torch.tanh(ref), atol=1e-5):
                hint = tr("层内多加了激活函数；本课程的 GCNLayer 只做 Â H W，激活放在模型的 forward 里",
                          "there is an extra activation inside the layer; this course's GCNLayer computes only "
                          "Â H W, and the activation goes in the model's forward")
            else:
                hint = tr("按 Kipf & Welling Eq. 8：H' = Â H W；注意是 Â 在左边乘（聚合的是节点那一维）",
                          "follow Kipf & Welling Eq. 8: H' = Â H W; note that Â multiplies from the left "
                          "(it aggregates along the node dimension)")
            return report(name, False, tr("形状对，但数值与用同一组权重按 Â X W 重算的结果不一致",
                                          "the shape is right, but the values don't match Â X W recomputed "
                                          "with the same weights"), hint)
    # Whether or not we could identify the weights, check permutation equivariance
    perm = torch.randperm(6, generator=torch.Generator().manual_seed(1))
    P = torch.eye(6)[perm]
    with torch.no_grad():
        out_p = layer(P @ X, P @ A_hat @ P.T)
    if not torch.allclose(out_p, P @ out, atol=1e-5):
        return report(name, False, tr("节点重新编号后，输出没有被同样地重新编号（不满足置换等变性）",
                                      "after relabeling the nodes, the output wasn't relabeled the same way "
                                      "(not permutation equivariant)"),
                      tr("检查是否在层里用到了节点的绝对位置（例如按下标切片、或把 Â 存成了固定的属性）",
                         "check whether the layer uses the nodes' absolute positions (e.g. slicing by index, "
                         "or storing Â as a fixed attribute)"))
    return report(name, True)


def permutation_equivariance(diff_node, diff_graph):
    """Two numbers: max|f(PX, PÂPᵀ) − P f(X, Â)| (node level, should be ≈ 0) and
    |readout(f(PX, PÂPᵀ)) − readout(f(X, Â))| (graph-level sum/mean readout, should be ≈ 0)."""
    name = tr("置换等变性 / 不变性验证", "Permutation equivariance / invariance")
    try:
        a, b = float(diff_node), float(diff_graph)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：节点级最大差异、图级读出的最大差异",
                                      "expected two numbers: the maximum node-level difference and the "
                                      "maximum difference of the graph-level readout"))
    if not (np.isfinite(a) and np.isfinite(b)):
        return report(name, False, tr("差异不是有限数", "the differences are not finite"))
    if a > 1e-4:
        return report(name, False, tr(f"节点级差异应≈0（浮点误差 < 1e-4），实际 {a:.2e}",
                                      f"the node-level difference should be ≈ 0 (floating-point error < 1e-4), "
                                      f"got {a:.2e}"),
                      tr("比较的是 f(PX, P Â Pᵀ) 与 P f(X, Â)——输出也要用同一个 P 重排；"
                         "节点重新编号时邻接矩阵的行和列都要换：P Â Pᵀ（只换 X 不换 Â 等于把图改了）",
                         "compare f(PX, P Â Pᵀ) with P f(X, Â): the output must be reordered with the same P too; "
                         "when you relabel the nodes, both the rows and the columns of the adjacency matrix "
                         "change: P Â Pᵀ (permuting X without Â amounts to changing the graph)"))
    if b > 1e-4:
        return report(name, False, tr(f"图级读出的差异应≈0，实际 {b:.2e}",
                                      f"the graph-level readout difference should be ≈ 0, got {b:.2e}"),
                      tr("读出要对节点那一维求和或平均：H.sum(dim=0)；它与节点顺序无关",
                         "the readout should sum or average over the node dimension: H.sum(dim=0); "
                         "it doesn't depend on the node order"))
    return report(name, True)


# ---------- S2 · Cora ----------
def cora_stats(n_nodes, n_features, n_classes, n_edges=None, n_train=None):
    name = tr("Cora 数据统计", "Cora statistics")
    got = {"n_nodes": n_nodes, "n_features": n_features, "n_classes": n_classes}
    for key, want in CORA.items():
        try:
            v = int(got[key])
        except (TypeError, ValueError):
            return report(name, False, tr(f"{key} 应是整数，实际 {got[key]!r}",
                                          f"{key} should be an integer, got {got[key]!r}"))
        if v != want:
            hints = {"n_nodes": tr("节点数可以直接从 Data 对象上读到（先 print(cora) 看看它有哪些属性）",
                                   "you can read the number of nodes straight off the Data object "
                                   "(print(cora) first to see its attributes)"),
                     "n_features": tr("特征维度就是节点特征矩阵 x 的列数（dataset 上也有对应的属性）",
                                      "the feature dimension is the number of columns of the node feature "
                                      "matrix x (dataset has a matching attribute too)"),
                     "n_classes": tr("类别数可以从 dataset 上读，也可以由标签的最大值推出（类别从 0 开始编号）",
                                     "you can read the number of classes from dataset, or work it out from "
                                     "the largest label (classes are numbered from 0)")}
            return report(name, False, tr(f"{key} 应为 {want}，实际 {v}", f"{key} should be {want}, got {v}"),
                          hints[key])
    if n_edges is not None:
        try:
            e = int(n_edges)
        except (TypeError, ValueError):
            return report(name, False, tr(f"n_edges 应是整数，实际 {n_edges!r}",
                                          f"n_edges should be an integer, got {n_edges!r}"))
        if e == 5429:
            return report(name, False, tr("5429 是原始 Cora 数据集文献里的引用数，不是 PyG 里的边数",
                                          "5429 is the number of citations reported in the literature for the "
                                          "original Cora dataset, not the number of edges in PyG"),
                          tr("PyG 的 data.num_edges 是 10556 条**有向**边（每条无向边存两次），即 5278 条无向边",
                             "PyG's data.num_edges is 10556 **directed** edges (each undirected edge is stored "
                             "twice), i.e. 5278 undirected edges"))
        if e not in (10556, 5278):
            return report(name, False, tr(f"n_edges 应为 10556（有向，data.num_edges）或 5278（无向），实际 {e}",
                                          f"n_edges should be 10556 (directed, data.num_edges) or 5278 "
                                          f"(undirected), got {e}"))
    if n_train is not None:
        try:
            t = int(n_train)
        except (TypeError, ValueError):
            return report(name, False, tr(f"n_train 应是整数，实际 {n_train!r}",
                                          f"n_train should be an integer, got {n_train!r}"))
        if t != 140:
            return report(name, False, tr(f"公开划分的训练节点应为 140（每类 20 个），实际 {t}",
                                          f"the public split should have 140 training nodes (20 per class), got {t}"),
                          tr("训练节点由 train_mask 标出：数的是其中 True 的个数，不是 mask 的长度",
                             "train_mask marks the training nodes: count its True entries, "
                             "not the length of the mask"))
    return report(name, True)


def mlp_cora_accuracy(acc):
    return _in_range(tr("Cora 上 MLP 基线测试准确率", "MLP baseline test accuracy on Cora"), acc, 0.45, 0.65,
                     tr("只用节点特征、不看图：Linear(1433, 16) → ReLU → Dropout(0.5) → Linear(16, 7)，"
                        "Adam lr 0.01、weight decay 5e-4、200 epochs，只在 train_mask 上算损失、在 test_mask 上评估；"
                        "本机实测 3 个种子 0.538–0.560（Kipf & Welling 表 3 的 MLP：55.1%）",
                        "node features only, no graph: Linear(1433, 16) → ReLU → Dropout(0.5) → Linear(16, 7), "
                        "Adam lr 0.01, weight decay 5e-4, 200 epochs; compute the loss on train_mask only and "
                        "evaluate on test_mask. Measured by the course author: 0.538–0.560 over 3 seeds "
                        "(Kipf & Welling Table 3, MLP: 55.1%)"))


def _eval_mode_accuracy(model, data):
    """Recompute the accuracy on data.test_mask in eval mode (dropout off), leaving the model's train/eval state as it was."""
    import torch
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            pred = model(data.x, data.edge_index).argmax(dim=1)
    finally:
        model.train(was_training)
    mask = data.test_mask
    return float((pred[mask] == data.y[mask]).float().mean())


def gcn_cora_accuracy(acc, model=None, data=None):
    """Test accuracy of a 2-layer GCN on the Cora public split.

    If you also pass model (the trained model) and data (PyG's Cora Data), the check recomputes the accuracy
    in eval mode and compares it with acc: if you forgot model.eval() at evaluation time (dropout still on),
    the number you report won't match the recomputed one."""
    name = tr("Cora 上 2 层 GCN 测试准确率", "2-layer GCN test accuracy on Cora")
    # Lower bound 0.785: a correct implementation gives 0.798–0.818 over 10 seeds locally;
    # forgetting eval() at evaluation time (dropout on) gives 0.755–0.777 over 10 seeds
    lo, hi = 0.785, 0.84
    hint = tr("GCNConv(1433, 16) → ReLU → Dropout(0.5) → GCNConv(16, 7)，其余同 MLP；"
              "本机实测 10 个种子 0.798–0.818（论文表 2：81.5%）。明显偏低时检查：forward 有没有把 "
              "edge_index 传给每一层；评估前有没有切到 eval 模式（dropout 在评估时必须关掉）",
              "GCNConv(1433, 16) → ReLU → Dropout(0.5) → GCNConv(16, 7), everything else as for the MLP; "
              "measured by the course author: 0.798–0.818 over 10 seeds (paper, Table 2: 81.5%). If yours is "
              "clearly lower, check that forward passes edge_index to every layer, and that you switched to "
              "eval mode before evaluating (dropout must be off at evaluation time)")
    try:
        in_band = bool(np.isfinite(float(acc)) and lo <= float(acc) <= hi)
    except (TypeError, ValueError):
        in_band = False
    if model is None and data is None or not in_band:
        return _in_range(name, acc, lo, hi, hint)     # without the cross-check, only check the range; outside it, fail
    if model is None or data is None:
        return report(name, False, tr("要对账就同时传入 model 与 data：ck.gcn_cora_accuracy(acc, model=..., data=cora)",
                                      "to cross-check, pass both model and data: "
                                      "ck.gcn_cora_accuracy(acc, model=..., data=cora)"))
    try:
        ref = _eval_mode_accuracy(model, data)
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"用传入的 model 在 data 上重算准确率时出错 {type(e).__name__}: {e}",
                                      f"error while recomputing the accuracy of the given model on data: "
                                      f"{type(e).__name__}: {e}"),
                      tr("model 应是训练好的模型本身，data 是 Planetoid 的 Cora（含 x、edge_index、y、test_mask）",
                         "model should be the trained model itself, and data the Planetoid Cora "
                         "(with x, edge_index, y, test_mask)"))
    if abs(float(acc) - ref) <= 0.0015:          # allow floating-point jitter of 1 test node
        return report(name, True)
    if model.training:
        hint = tr("模型现在仍处于 train 模式：评估时 dropout 还开着，每次前向都随机丢掉一半隐单元，"
                  "准确率偏低而且每次不同。评估前先切换到 eval 模式",
                  "the model is still in train mode: dropout stays on during evaluation, so every forward pass "
                  "randomly drops half the hidden units, and the accuracy comes out low and different each time. "
                  "Switch to eval mode before evaluating")
    else:
        hint = tr("检查评估用的是不是这个模型、这份数据与 test_mask；"
                  "以及计算准确率时模型是否处于 eval 模式（之后再切回 eval 不算数）",
                  "check that you evaluated this model, on this data, with test_mask, and that the model was in "
                  "eval mode when you computed the accuracy (switching to eval afterwards doesn't count)")
    return report(name, False, tr(f"你报告的 {float(acc):.4f} 与用这个模型在 eval 模式下重算的 {ref:.4f} 不一致",
                                  f"the {float(acc):.4f} you reported doesn't match the {ref:.4f} recomputed with "
                                  f"this model in eval mode"), hint)


def oversmoothing(acc2, acc8):
    name = tr("过平滑：8 层 vs 2 层 GCN", "Over-smoothing: 8-layer vs 2-layer GCN")
    try:
        a2, a8 = float(acc2), float(acc8)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：2 层的测试准确率、8 层的测试准确率",
                                      "expected two numbers: the 2-layer test accuracy and the 8-layer test accuracy"))
    if not (np.isfinite(a2) and np.isfinite(a8) and 0 <= a2 <= 1 and 0 <= a8 <= 1):
        return report(name, False, tr(f"准确率应在 [0, 1] 内，实际 {a2}, {a8}",
                                      f"accuracies should be in [0, 1], got {a2}, {a8}"))
    if a2 < 0.70:
        return report(name, False, tr(f"2 层 GCN 应在 0.80 左右，实际 {a2:.4f}",
                                      f"the 2-layer GCN should be around 0.80, got {a2:.4f}"),
                      tr("先让 2 层模型达到正常水平再比较",
                         "get the 2-layer model to a normal level first, then compare"))
    return report(name, a8 < a2 - 0.05,
                  tr(f"8 层应比 2 层低 5 个百分点以上，实际 2 层 {a2:.4f} / 8 层 {a8:.4f}",
                     f"8 layers should be more than 5 percentage points below 2 layers; "
                     f"got 2 layers {a2:.4f} / 8 layers {a8:.4f}"),
                  tr("8 层要真的叠 8 个 GCNConv（中间层 16 → 16），其余设置与 2 层完全相同；"
                     "本机实测（原始 0/1 特征）8 层约 0.62",
                     "8 layers must really stack 8 GCNConv layers (hidden layers 16 → 16), with every other "
                     "setting the same as for 2 layers; measured by the course author (raw 0/1 features): "
                     "about 0.62 with 8 layers"))


# ---------- S3 · Sentence embeddings ----------
def mean_pool(fn):
    """fn(last_hidden_state, attention_mask): (B, T, H) and (B, T) -> (B, H), averaging only positions where attention_mask is 1."""
    import torch
    name = tr("按 attention_mask 的平均池化", "Mean pooling with attention_mask")
    torch.manual_seed(0)
    h = torch.randn(3, 5, 4)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    h[mask == 0] = 100.0                    # fill padding with a large number, so ignoring the mask shows up at once
    h_before, mask_before = h.clone(), mask.clone()
    ok, got = safe_call(name, fn, h, mask)
    if not ok:
        return False
    if not (torch.equal(h, h_before) and torch.equal(mask, mask_before)):
        return report(name, False, tr("函数改动了传进来的张量", "the function modified the tensors that were passed in"),
                      tr("不要原地修改输入（例如 h *= mask）；写成 h * m",
                         "don't modify the inputs in place (e.g. h *= mask); write h * m"))
    try:
        got = _np(got)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应返回 (B, H) 张量，实际是 {type(got).__name__}",
                                      f"expected a (B, H) tensor, got {type(got).__name__}"))
    hd, md = h.double().numpy(), mask.double().numpy()
    want = (hd * md[..., None]).sum(1) / md.sum(1, keepdims=True)
    if got.shape != want.shape:
        return report(name, False, tr(f"输入 (3, 5, 4) 与 mask (3, 5) 时输出形状应为 (3, 4)，实际 {got.shape}",
                                      f"with input (3, 5, 4) and mask (3, 5) the output shape should be (3, 4), "
                                      f"got {got.shape}"),
                      tr("沿 token 那一维（dim=1）求和；mask 先 unsqueeze(-1) 变成 (B, T, 1) 才能和 (B, T, H) 相乘",
                         "sum along the token dimension (dim=1); unsqueeze(-1) the mask to (B, T, 1) first so it "
                         "can multiply (B, T, H)"))
    if np.allclose(got, want, atol=1e-5):
        return report(name, True)
    if np.allclose(got, hd.mean(1), atol=1e-4):
        hint = tr("你对所有位置（含 padding）取了平均；只平均 attention_mask 为 1 的位置",
                  "you averaged over all positions (padding included); average only the positions where "
                  "attention_mask is 1")
    elif np.allclose(got, (hd * md[..., None]).sum(1), atol=1e-4):
        hint = tr("只做了加权求和，还要除以每个句子的真实 token 数：mask.sum(dim=1)",
                  "you only computed the weighted sum; you still need to divide by each sentence's number of "
                  "real tokens: mask.sum(dim=1)")
    elif np.allclose(got, (hd * md[..., None]).sum(1) / hd.shape[1], atol=1e-4):
        hint = tr("除数应是每个句子的真实 token 数 mask.sum(dim=1, keepdim=True)，而不是总长度 T",
                  "divide by each sentence's number of real tokens, mask.sum(dim=1, keepdim=True), "
                  "not by the total length T")
    elif np.allclose(got, hd[:, 0], atol=1e-4):
        hint = tr("你取的是第一个位置（[CLS]）的向量；这一题要的是按 mask 平均",
                  "you took the vector at the first position ([CLS]); this exercise asks for the mask-weighted mean")
    else:
        hint = tr("思路：先让 mask 能和 (B, T, H) 的隐藏状态逐元素相乘（形状要对齐、类型要是浮点），"
                  "把 padding 位置清零后沿 token 维求和，再除以每句的真实 token 数",
                  "approach: first make the mask multipliable element-wise with the (B, T, H) hidden states "
                  "(matching shape, floating-point type), zero out the padding positions and sum along the "
                  "token dimension, then divide by each sentence's number of real tokens")
    return report(name, False, tr("与参考结果不一致", "doesn't match the reference"), hint)


def probe_accuracy(acc):
    return _in_range(tr("DistilBERT 嵌入 + 逻辑回归（线性探针）测试准确率",
                        "DistilBERT embeddings + logistic regression (linear probe) test accuracy"), acc, 0.80, 0.89,
                     tr("冻结的 distilbert-base-uncased、max_length 256、torch.no_grad() 下取 last_hidden_state；"
                        "mean-pool 要按 attention_mask 加权。本机实测：只用前 500/500 条时 mean-pool 0.816、"
                        "[CLS] 0.830；全量 5000/2000 时两者都在 0.85–0.87 之间。明显偏低时检查：模型是否处于 eval 模式、"
                        "嵌入与标签的顺序是否对得上",
                        "frozen distilbert-base-uncased, max_length 256, last_hidden_state taken under "
                        "torch.no_grad(); mean-pool must be weighted by attention_mask. Measured by the course "
                        "author: with only the first 500/500 reviews, mean-pool 0.816 and [CLS] 0.830; with the "
                        "full 5000/2000, both between 0.85 and 0.87. If yours is clearly lower, check that the "
                        "model is in eval mode and that the embeddings and labels are in the same order"))


def tfidf_baseline(acc):
    return _in_range(tr("TF-IDF + 逻辑回归基线", "TF-IDF + logistic regression baseline"), acc, 0.85, 0.88,
                     tr("与第 6 周完全相同：TfidfVectorizer(min_df=2) 只在训练集上 fit，"
                        "LogisticRegression(max_iter=1000)；本机实测 0.8665",
                        "exactly as in week 6: TfidfVectorizer(min_df=2) fit on the training set only, "
                        "LogisticRegression(max_iter=1000); measured by the course author: 0.8665"))


# ---------- Homework: GCN depth ablation (checks the structure only, not the values) ----------
def gcn_depth_results(results):
    """Expected structure: results["MLP"] and results[L] (L in {1, 2, 4, 8}) are all
    {"accs": [test accuracies of 3 seeds], "mean": float, "std": float}."""
    name = tr("GCN 层数消融结果结构", "Structure of the GCN depth-ablation results")
    if not isinstance(results, dict):
        return report(name, False, tr(f"results 应是 dict，实际是 {type(results).__name__}",
                                      f"results should be a dict, got {type(results).__name__}"))
    keys = set()
    for k in results:
        if isinstance(k, str) and k.upper() == "MLP":
            keys.add("MLP")
            continue
        try:
            keys.add(int(k))
        except (TypeError, ValueError):
            return report(name, False, tr(f"键应是 \"MLP\" 或层数（整数），实际出现 {k!r}",
                                          f"keys should be \"MLP\" or a number of layers (an integer), "
                                          f"found {k!r}"))
    expected = {"MLP", *GCN_DEPTHS}
    if keys != expected:
        missing = sorted(map(str, expected - keys))
        extra = sorted(map(str, keys - expected))
        return report(name, False, tr(f"应恰好包含 MLP 基线与层数 {list(GCN_DEPTHS)}；缺 {missing}，多 {extra}",
                                      f"should contain exactly the MLP baseline and the depths {list(GCN_DEPTHS)}; "
                                      f"missing {missing}, extra {extra}"),
                      tr("没有基线的消融无法解读：results[\"MLP\"] 也要跑 3 个种子",
                         "an ablation without a baseline can't be interpreted: run results[\"MLP\"] "
                         "with 3 seeds too"))
    accs_by_key = {}
    for k, v in results.items():
        if not isinstance(v, dict) or not {"accs", "mean", "std"} <= set(v):
            return report(name, False, tr(f"results[{k!r}] 应是含 accs / mean / std 的 dict，实际 {v!r}",
                                          f"results[{k!r}] should be a dict with accs / mean / std, got {v!r}"))
        try:
            accs = [float(a) for a in v["accs"]]
        except (TypeError, ValueError):
            return report(name, False, tr(f"results[{k!r}]['accs'] 应是数的列表",
                                          f"results[{k!r}]['accs'] should be a list of numbers"))
        if len(accs) != N_SEEDS:
            return report(name, False, tr(f"results[{k!r}]['accs'] 应是 {N_SEEDS} 个种子的结果，实际 {len(accs)} 个",
                                          f"results[{k!r}]['accs'] should hold the results of {N_SEEDS} seeds, "
                                          f"got {len(accs)}"),
                          tr("同一配置跑 seed 0/1/2 三次——少于 3 个种子无法报告均值±标准差",
                             "run the same configuration three times, with seeds 0/1/2: with fewer than 3 seeds "
                             "you can't report mean ± std"))
        if not all(np.isfinite(a) and 0.0 <= a <= 1.0 for a in accs):
            return report(name, False, tr(f"results[{k!r}]['accs'] 里有不在 [0, 1] 的值：{accs}",
                                          f"results[{k!r}]['accs'] contains values outside [0, 1]: {accs}"))
        m, s = float(np.mean(accs)), float(np.std(accs, ddof=1))
        try:
            mean_ok = abs(float(v["mean"]) - m) <= 1e-6
            std_ok = min(abs(float(v["std"]) - s), abs(float(v["std"]) - float(np.std(accs)))) <= 1e-6
        except (TypeError, ValueError):
            return report(name, False, tr(f"results[{k!r}] 的 mean / std 应是数",
                                          f"mean / std in results[{k!r}] should be numbers"))
        if not mean_ok:
            return report(name, False, tr(f"results[{k!r}]['mean'] 与 accs 的均值不一致",
                                          f"results[{k!r}]['mean'] doesn't match the mean of accs"),
                          "mean, std = experiments.mean_std(accs)")
        if not std_ok:
            return report(name, False, tr(f"results[{k!r}]['std'] 与 accs 的标准差不一致",
                                          f"results[{k!r}]['std'] doesn't match the standard deviation of accs"),
                          "mean, std = experiments.mean_std(accs)")
        accs_by_key[k] = tuple(round(a, 6) for a in accs)
    gcn_rows = [a for k, a in accs_by_key.items() if not (isinstance(k, str) and k.upper() == "MLP")]
    if len(set(gcn_rows)) == 1:
        return report(name, False, tr("四种层数的 accs 完全相同——层数真的改了吗？",
                                      "the accs of all four depths are identical: did the number of layers "
                                      "really change?"),
                      tr("检查建模型时是否把 num_layers 传进去了",
                         "check that you passed num_layers when building the model"))
    return report(name, True)
