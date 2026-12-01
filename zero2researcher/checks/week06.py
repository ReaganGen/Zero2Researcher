"""Week 6 self-checks. Usage: from zero2researcher.checks import week06 as ck; ck.kmeans_ari(ari)

For function exercises, pass the function itself (no parentheses), e.g. ck.numerical_gradient(numerical_gradient);
for everything else, pass the number you computed. Results that involve randomness are checked against a sensible range.
Checks whose names say "values only" cannot detect a wrong method (e.g. fitting the vectorizer on train + test barely
changes the baseline-ladder scores), so check the split and the fitting against the lecture yourself. Exceptions:
ck.leak_fixed in the planted-leak exercise checks each of the three fixes, not just the accuracy;
ck.nb_lr_curve in homework B recomputes two cells to catch "vocabulary fixed on the whole training set".
ck.pca_from_scratch compares only the directions of the principal components (|dot product|), not their signs:
the sign depends on the linear-algebra library, and both are correct.
"""
import functools
import math

import numpy as np

from . import report, close, safe_call
from .. import data, tr


# ---------- reference implementations ----------
def _digits():
    from sklearn.datasets import load_digits
    d = load_digits()
    return d.data, d.target


def _digits_pca_evr():
    from sklearn.decomposition import PCA
    X, _ = _digits()
    return PCA().fit(X).explained_variance_ratio_


def _kmeans_ari():
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    X, y = _digits()
    km = KMeans(n_clusters=10, n_init=10, random_state=42).fit(X)
    return adjusted_rand_score(y, km.labels_)


def _pca_dims_accs(dims=(5, 10, 20, 40)):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    X, y = _digits()
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0, stratify=y)
    accs = []
    for d in dims:
        pipe = make_pipeline(PCA(n_components=d, random_state=0),
                             LogisticRegression(max_iter=2000))
        accs.append(pipe.fit(Xtr, ytr).score(Xte, yte))
    return accs


def _num_grad(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


@functools.lru_cache(maxsize=1)
def _leak_data_cached():
    """Exactly the same as the "senior labmate's data preparation" cell of the 06_exercises planted-leak
    exercise: returns (train_df, contaminated test_df)."""
    import pandas as pd
    rng = np.random.default_rng(2026)
    train_df = data.load_imdb("train")
    test_df = data.load_imdb("test")
    src = rng.choice(len(train_df), size=300, replace=False)
    dst = rng.choice(len(test_df), size=300, replace=False)
    keep = np.setdiff1d(np.arange(len(test_df)), dst)
    test_df = pd.concat([test_df.iloc[keep], train_df.iloc[src][["text", "label"]]],
                        ignore_index=True)
    train_df = train_df.sort_values("label", kind="stable").reset_index(drop=True)
    test_df = test_df.sort_values("label", kind="stable").reset_index(drop=True)
    train_df["sample_id"] = np.arange(len(train_df))
    test_df["sample_id"] = np.arange(len(test_df))
    return train_df, test_df


def _leak_data():
    train_df, test_df = _leak_data_cached()
    return train_df.copy(), test_df.copy()


@functools.lru_cache(maxsize=1)
def _leak_reference_acc():
    """Reference accuracy with all three leaks fixed (sklearn 1.9.1 on the dev machine: 0.8635, 1700 test samples)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    train_df, test_df = _leak_data_cached()
    clean = test_df[~test_df["text"].isin(set(train_df["text"]))]
    vec = TfidfVectorizer(min_df=2).fit(train_df["text"])
    clf = LogisticRegression(max_iter=1000).fit(vec.transform(train_df["text"]), train_df["label"])
    return float(clf.score(vec.transform(clean["text"]), clean["label"]))


def _pca_ref(X, k):
    """Reference answer: center -> covariance (divided by n-1) -> eigh -> take the top k in descending order.
    components has one principal component per row."""
    mean = X.mean(axis=0)
    Xc = X - mean
    eigvals, eigvecs = np.linalg.eigh(Xc.T @ Xc / (len(X) - 1))
    order = np.argsort(eigvals)[::-1][:k]
    return mean, eigvecs[:, order].T, eigvals[order]


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _logistic_grad_ref(X, y, w, b):
    err = _sigmoid(X @ w + b) - y
    return X.T @ err / len(y), float(np.mean(err))


NB_LR_SIZES = (50, 100, 200, 500, 1000, 2000, 4000)
NB_LR_SEEDS = 10


def _nb_lr_cell(n, seed, refit=True):
    """One cell of homework B: (NB accuracy, LR accuracy) on the seed-th training subset of size n.
    refit=False is the typical mistake: the vocabulary is fixed on all 5000 training reviews and only
    transform is applied to the subset."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    train, test = data.load_imdb("train"), data.load_imdb("test")
    idx = np.random.default_rng(seed).choice(len(train), size=n, replace=False)
    sub = train.iloc[idx]
    if refit:
        vec = CountVectorizer(min_df=2)
        X_sub = vec.fit_transform(sub["text"])
    else:
        vec = CountVectorizer(min_df=2).fit(train["text"])
        X_sub = vec.transform(sub["text"])
    X_te = vec.transform(test["text"])
    return (float(MultinomialNB().fit(X_sub, sub["label"]).score(X_te, test["label"])),
            float(LogisticRegression(max_iter=1000).fit(X_sub, sub["label"]).score(X_te, test["label"])))


def _in_range(name, value, lo, hi, hint=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(value).__name__}",
                                      f"expected a number, got {type(value).__name__}"))
    return report(name, lo <= v <= hi,
                  tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}", f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


# ---------- lecture ----------
def pca_evr(evr2):
    name = tr("前两个主成分解释方差比", "Explained variance ratio of the first two components")
    evr2 = np.asarray(evr2, dtype=float).ravel()
    if evr2.shape != (2,):
        return report(name, False, tr(f"应传入前 2 个数，实际 shape {evr2.shape}",
                                      f"expected the first 2 numbers, got shape {evr2.shape}"),
                      "PCA().fit(X).explained_variance_ratio_[:2]")
    exp = _digits_pca_evr()[:2]
    return report(name, np.allclose(evr2, exp, atol=5e-3),
                  tr(f"期望约 {np.round(exp, 3)}，实际 {np.round(evr2, 3)}",
                     f"expected about {np.round(exp, 3)}, got {np.round(evr2, 3)}"),
                  tr("对 digits 的 64 维原始像素（不要标准化）做 PCA().fit(X)",
                     "run PCA().fit(X) on the 64 raw digits pixels (don't standardize them)"))


def pca_from_scratch(fn):
    """Lecture S1: pca_from_scratch(X, k) -> (mean, components (k, d) with one principal component per row,
    explained_variance (k,)).

    The sign of a principal component is not unique (multiplied by -1 it is still an eigenvector, and which sign
    eigh returns depends on the linear-algebra library), so only |dot product| is compared, not the sign.
    """
    from sklearn.decomposition import PCA
    name = "pca_from_scratch"
    rng = np.random.default_rng(5)
    X_rand = rng.normal(size=(60, 5)) @ rng.normal(size=(5, 5)) + 3.0     # correlated columns, nonzero mean
    X_digits, _ = _digits()
    for X, k in [(X_rand, 3), (X_digits, 10)]:
        ok, got = safe_call(name, fn, X.copy(), k)
        if not ok:
            return False
        try:
            mean, comps, ev = (np.asarray(g, dtype=float) for g in got)
        except (TypeError, ValueError):
            return report(name, False, tr("应返回 (mean, components, explained_variance) 三个数组",
                                          "should return three arrays: (mean, components, explained_variance)"))
        d = X.shape[1]
        sk = PCA(n_components=k).fit(X)
        if comps.shape == (d, k):
            return report(name, False, tr(f"components 的 shape 应为 ({k}, {d})：每一行是一个主成分",
                                          f"components should have shape ({k}, {d}): one principal component per row"),
                          tr("eigh 返回的特征向量是'列'，取出前 k 个以后转置一下",
                             "eigh returns the eigenvectors as columns; transpose after taking the top k"))
        if comps.shape != (k, d) or ev.shape != (k,) or mean.shape != (d,):
            return report(name, False, tr(f"shape 不对：mean 应为 ({d},)，components 应为 ({k}, {d})，"
                                          f"explained_variance 应为 ({k},)",
                                          f"wrong shapes: mean should be ({d},), components ({k}, {d}), "
                                          f"explained_variance ({k},)"))
        if not np.allclose(mean, sk.mean_, atol=1e-10):
            return report(name, False, tr("mean 不对", "mean is wrong"),
                          tr("mean = X.mean(axis=0)，再用它中心化：Xc = X - mean",
                             "mean = X.mean(axis=0), then center with it: Xc = X - mean"))
        if np.any(np.diff(ev) > 1e-12 * max(1.0, abs(ev).max())):
            return report(name, False, tr("explained_variance 没有按从大到小排列",
                                          "explained_variance is not sorted from largest to smallest"),
                          tr("np.linalg.eigh 按特征值从小到大返回；用 np.argsort(eigvals)[::-1] 重排，"
                             "特征值和特征向量要按同一个顺序取",
                             "np.linalg.eigh returns eigenvalues from smallest to largest; reorder with "
                             "np.argsort(eigvals)[::-1], and take eigenvalues and eigenvectors in the same order"))
        if np.allclose(ev, sk.explained_variance_ * (len(X) - 1) / len(X), rtol=1e-8):
            return report(name, False, tr("方差差了一个因子 (n−1)/n", "the variances are off by a factor of (n−1)/n"),
                          tr("协方差除以 n − 1（与 sklearn 一致）：Xc.T @ Xc / (len(X) - 1)",
                             "divide the covariance by n − 1 (as sklearn does): Xc.T @ Xc / (len(X) - 1)"))
        if not np.allclose(ev, sk.explained_variance_, rtol=1e-8, atol=1e-10):
            return report(name, False, tr("explained_variance 与 sklearn 不一致（相对容差 1e-8）",
                                          "explained_variance does not match sklearn (relative tolerance 1e-8)"),
                          tr("中心化 → 协方差 Xc.T @ Xc / (n - 1) → np.linalg.eigh → 降序取前 k 个",
                             "center -> covariance Xc.T @ Xc / (n - 1) -> np.linalg.eigh -> "
                             "take the top k in descending order"))
        dots = np.abs(np.sum(comps * sk.components_, axis=1))
        if not np.all(dots > 1 - 1e-8):
            return report(name, False, tr("主成分的方向与 sklearn 不一致（符号可以相反，方向必须相同）",
                                          "the principal components point in different directions from sklearn's "
                                          "(the sign may be flipped, but the line must be the same)"),
                          tr("主成分是协方差矩阵的单位特征向量；特征向量要和排好序的特征值一一对应",
                             "the principal components are unit eigenvectors of the covariance matrix; each "
                             "eigenvector must stay paired with its eigenvalue after sorting"))
    return report(name, True)


def reconstruction_errors(ks, errs):
    """Lecture S1: reconstruction error on digits when keeping the top k principal components (per-pixel MSE,
    pixels 0-16). Compared with sklearn's inverse_transform."""
    from sklearn.decomposition import PCA
    name = tr("PCA 重建误差", "PCA reconstruction error")
    try:
        ks = [int(k) for k in ks]
        errs = np.ravel(np.asarray(errs, dtype=float))
    except (TypeError, ValueError):
        return report(name, False, tr("应传入 ks 和对应的重建误差：ck.reconstruction_errors(ks, errs)",
                                      "pass ks and the matching reconstruction errors: ck.reconstruction_errors(ks, errs)"))
    if len(ks) != errs.size or not ks:
        return report(name, False, tr(f"ks 与 errs 应一样长，实际 {len(ks)} 与 {errs.size}",
                                      f"ks and errs should have the same length, got {len(ks)} and {errs.size}"))
    if any(k < 1 or k > 64 for k in ks):
        return report(name, False, tr("k 应在 1 到 64 之间", "k should be between 1 and 64"))
    X, _ = _digits()
    for k, e in zip(ks, errs):
        sk = PCA(n_components=k).fit(X)
        Xhat = sk.inverse_transform(sk.transform(X))
        ref = float(np.mean((X - Xhat) ** 2))
        if not math.isclose(e, ref, rel_tol=1e-6, abs_tol=1e-9):
            hint = tr("Xhat = (Xc @ V.T) @ V + mean：先投影到前 k 个主成分，再映射回 64 维、把均值加回去",
                      "Xhat = (Xc @ V.T) @ V + mean: project onto the top k principal components, map back "
                      "to 64 dimensions, and add the mean back")
            if math.isclose(e, float(np.mean((X - (Xhat - sk.mean_)) ** 2)), rel_tol=1e-6):
                hint = tr("解压以后要把均值加回去：Xhat = (Xc @ V.T) @ V + mean",
                          "add the mean back after decompressing: Xhat = (Xc @ V.T) @ V + mean")
            return report(name, False, tr(f"k = {k} 时重建误差应约为 {ref:.4f}，实际 {e:.4f}",
                                          f"for k = {k} the reconstruction error should be about {ref:.4f}, got {e:.4f}"),
                          hint)
    return report(name, True)


def logistic_grad(fn):
    """Lecture S2: logistic_grad(X, y, w, b) -> (grad_w, grad_b), the gradient of the mean cross-entropy.
    On failure it only gives the method and never prints the expected values."""
    name = tr("逻辑回归梯度", "Logistic regression gradient")
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 3))
    y = rng.integers(0, 2, 30).astype(float)
    w, b = rng.normal(size=3), 0.4
    ok, got = safe_call(name, fn, X.copy(), y.copy(), w.copy(), b)
    if not ok:
        return False
    try:
        gw, gb = got
        gw = np.ravel(np.asarray(gw, dtype=float))
        gb = float(np.ravel(np.asarray(gb, dtype=float))[0])
    except (TypeError, ValueError, IndexError):
        return report(name, False, tr("应返回 (grad_w, grad_b) 两个值", "should return two values: (grad_w, grad_b)"))
    exp_w, exp_b = _logistic_grad_ref(X, y, w, b)
    if gw.shape == exp_w.shape and np.allclose(gw, exp_w, atol=1e-8) and abs(gb - exp_b) < 1e-8:
        return report(name, True)
    if gw.shape != exp_w.shape:
        return report(name, False, tr(f"grad_w 的长度应等于特征数 {exp_w.shape[0]}，实际 {gw.shape[0]}",
                                      f"grad_w should have one entry per feature ({exp_w.shape[0]}), got {gw.shape[0]}"),
                      tr("grad_w = X.T @ (误差) / n：(d, n) @ (n,) → (d,)",
                         "grad_w = X.T @ (error) / n: (d, n) @ (n,) → (d,)"))
    p = _sigmoid(X @ w + b)
    hint = tr("按计算图从输出往回乘：dL/dz = σ(z) − y，dz/dw = x；再对 n 个样本取平均",
              "multiply backward along the computational graph from the output: dL/dz = σ(z) − y, dz/dw = x; "
              "then average over the n samples")
    if np.allclose(gw, -exp_w, atol=1e-8):
        hint = tr("符号反了：误差项是（预测概率 − 标签），即 σ(z) − y",
                  "the sign is flipped: the error term is (predicted probability − label), i.e. σ(z) − y")
    elif np.allclose(gw, exp_w * len(y), atol=1e-6):
        hint = tr("少了 1/n：损失是平均交叉熵，梯度也要对样本取平均",
                  "the 1/n is missing: the loss is the mean cross-entropy, so the gradient is averaged over samples too")
    elif np.allclose(gw, X.T @ ((p - y) * p * (1 - p)) / len(y), atol=1e-8):
        hint = tr("多乘了 σ'(z) = σ(1 − σ)：交叉熵对 p 求导得到的分母 p(1 − p) 正好把它约掉，最后只剩 σ − y",
                  "there is an extra factor σ'(z) = σ(1 − σ): the denominator p(1 − p) from differentiating the "
                  "cross-entropy with respect to p cancels it exactly, leaving just σ − y")
    return report(name, False, tr("与解析梯度不一致（容差 1e-8）",
                                  "does not match the analytic gradient (tolerance 1e-8)"), hint)


def kmeans_ari(ari):
    # Upper bound relaxed to 0.80: omitting n_init (sklearn's default n_init="auto" runs k-means++ once) with
    # random_state=42 gives ARI = 0.726, which is a legitimate solution; the lower bound 0.60 still rejects
    # "standardize first" (0.534).
    return _in_range(tr("k-means 与真实标签的 ARI", "ARI of k-means against the true labels"), ari, 0.60, 0.80,
                     tr("KMeans(n_clusters=10, n_init=10, random_state=42) 作用在原始像素上；"
                        "如果你先做了 StandardScaler，ARI 会掉到 0.53 左右——本课固定用原始像素",
                        "apply KMeans(n_clusters=10, n_init=10, random_state=42) to the raw pixels; "
                        "if you ran StandardScaler first, ARI drops to about 0.53. This course always uses raw pixels"))


def analytic_derivative(value):
    """06_exercises E1: the hand-derived derivative of g(x) = x³ + 2x at x = 2. On failure it gives the method,
    never the answer."""
    name = tr("g'(2) 手推", "g'(2) by hand")
    exp = 3 * 2.0 ** 2 + 2
    try:
        v = float(value)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(value).__name__}",
                                      f"expected a number, got {type(value).__name__}"))
    return report(name, abs(v - exp) < 1e-9, tr(f"实际 {v}，与解析答案不符", f"got {v}, which is not the analytic answer"),
                  tr("先分别对 x³ 和 2x 求导、相加得到 g'(x)，再代入 x = 2；"
                     "可以拿你写的 numerical_gradient 的结果来核对",
                     "differentiate x³ and 2x separately and add them to get g'(x), then plug in x = 2; "
                     "you can check it against your numerical_gradient"))


def numerical_gradient(fn):
    cases = [
        (lambda x: x ** 2, 3.0, 6.0),
        (lambda x: (3 * x + 2) ** 2, 1.0, 30.0),
        (math.sin, 0.5, math.cos(0.5)),
    ]
    for f, x, exp in cases:
        ok, got = safe_call("numerical_gradient", fn, f, x)
        if not ok:
            return False
        if not close(got, exp, tol=1e-3):
            return report("numerical_gradient", False,
                          tr(f"在 x={x} 处期望约 {exp:.4f}，实际 {got}", f"at x={x} expected about {exp:.4f}, got {got}"),
                          tr("中心差分：(f(x + h) - f(x - h)) / (2 * h)，h 取 1e-5 左右",
                             "central difference: (f(x + h) - f(x - h)) / (2 * h), with h around 1e-5"))
    return report("numerical_gradient", True)


def baseline_ladder(majority, bow, tfidf):
    checks = [
        (tr("多数类基线", "Majority-class baseline"), majority, 0.49, 0.51,
         tr('预测训练集里最多的那一类，再到测试集上打分：DummyClassifier(strategy="most_frequent")',
            'predict the most common class of the training set, then score on the test set: '
            'DummyClassifier(strategy="most_frequent")')),
        (tr("词袋 + 逻辑回归", "Bag of words + logistic regression"), bow, 0.84, 0.87,
         tr("CountVectorizer(min_df=2) 只在训练集上 fit；LogisticRegression(max_iter=1000)",
            "fit CountVectorizer(min_df=2) on the training set only; LogisticRegression(max_iter=1000)")),
        (tr("TF-IDF + 逻辑回归", "TF-IDF + logistic regression"), tfidf, 0.85, 0.88,
         tr("TfidfVectorizer(min_df=2) 只在训练集上 fit", "fit TfidfVectorizer(min_df=2) on the training set only")),
    ]
    for name, v, lo, hi, hint in checks:
        if not _in_range(name, v, lo, hi, hint):
            return False
    return report(tr("基线阶梯（只核对数值）", "Baseline ladder (values only)"), float(tfidf) >= float(bow) - 0.005,
                  tr(f"TF-IDF（{float(tfidf):.4f}）不应明显低于词袋（{float(bow):.4f}）",
                     f"TF-IDF ({float(tfidf):.4f}) should not be clearly below bag of words ({float(bow):.4f})"),
                  tr("检查两级是否用了同一份训练/测试划分与同一个分类器",
                     "check that both rungs use the same train/test split and the same classifier"))


def nb_baseline(acc):
    # sklearn 1.9.1 on the dev machine: bag of words (min_df=2) + MultinomialNB(alpha=1) 0.819; alpha=0.1/0.5/2 give
    # 0.8065/0.814/0.825, TF-IDF features 0.8245, binary bag of words 0.826, all inside the range;
    # bag of words + logistic regression (0.855) is not.
    return _in_range(tr("词袋 + 朴素贝叶斯（只核对数值）", "Bag of words + naive Bayes (values only)"), acc, 0.80, 0.84,
                     tr("CountVectorizer(min_df=2) 只在训练集上 fit；MultinomialNB() 用默认的 alpha=1",
                        "fit CountVectorizer(min_df=2) on the training set only; use MultinomialNB() with the "
                        "default alpha=1"))


def leak_inflated_accuracy(acc):
    return _in_range(tr("污染流水线的测试准确率", "Test accuracy of the contaminated pipeline"), acc, 0.95, 1.0,
                     tr("直接运行给出的流水线即可——它应高得不像话（约 0.99），这正是问题所在",
                        "just run the pipeline as given. It should be implausibly high (about 0.99), "
                        "and that is exactly the problem"))


# ---------- planted-leak hunt: check each of the three fixes ----------
# Accuracy alone is not enough: removing only sample_id and leaving the other two leaks gives 0.8785, which is also
# in the "reasonable" range; fixing or not fixing the vectorizer fit on train + test barely changes the accuracy
# (0.8618 / 0.8635 vs 0.8635).
# So leak_fixed checks separately: (1) the classifier's input is vocabulary features only; (2) the evaluation test
# set has no duplicates with the training set and nothing extra was removed; (3) the vectorizer's vocabulary and idf
# match the same parameters fitted on the training set only; (4) fixed_acc really comes from these three parts and
# is close to the reference value.
# Hints only point from "symptom -> what to check next" and never state the fix (the answer lives only in the
# reference-solution cell of the dev repo).
# The first failure of an item gives a level-1 hint; later failures give the level-2 hint (a diagnostic experiment).
def _leak_hints():
    return {
        "features": (tr("除了影评文本，模型还在用别的信息。把 make_features 拼出来的每一列都列出来，逐列问自己："
                        "部署时来了一条新影评，这一列的值从哪里来？它和标签之间有没有不该有的关系？",
                        "The model is using information besides the review text. List every column that "
                        "make_features puts together and ask of each one: when a new review arrives after "
                        "deployment, where does this column's value come from? Is it related to the label in a "
                        "way it shouldn't be?"),
                     tr("诊断实验：只用那一列额外特征训练一个逻辑回归，看它单独能拿到多少测试准确率；"
                        "再回到数据准备那一格，看这一列是在什么操作之后生成的",
                        "Diagnostic experiment: train a logistic regression on that one extra column alone and see "
                        "what test accuracy it gets by itself; then go back to the data-preparation cell and see "
                        "which operation that column was created after")),
        "test": (tr("评估用的测试集还不'干净'：合格的测试集里，不应有模型训练时已经见过的样本。"
                    "回到数据准备那一格，逐行读测试集是怎么拼出来的",
                    "The test set used for evaluation is not 'clean' yet: a proper test set must not contain "
                    "samples the model already saw during training. Go back to the data-preparation cell and read, "
                    "line by line, how the test set was put together"),
                 tr("诊断实验：数一数 test_ok 里有多少条影评在 train_df 里一字不差地出现过（两个 set 求交集）。"
                    "这些样本上的'测试成绩'衡量的是什么？",
                    "Diagnostic experiment: count how many reviews in test_ok also appear word for word in "
                    "train_df (intersect two sets). What does a 'test score' on those samples measure?")),
        "vec": (tr("仍有测试集的信息流进了训练流程：检查流水线里每一个调用了 fit 的地方，它看到的是哪些数据？"
                   "（第 5 周的底线：凡是从数据里学参数的步骤，都只能看训练数据）",
                   "Information from the test set still flows into training: for every place in the pipeline "
                   "that calls fit, which data does it see? (The week 5 ground rule: any step that learns "
                   "parameters from data may look at the training data only)"),
                tr("诊断实验：把 len(vec_ok.vocabulary_) 和一个同样参数、只在 train_df[\"text\"] 上 fit 的向量化器的词表大小比一比",
                   "Diagnostic experiment: compare len(vec_ok.vocabulary_) with the vocabulary size of a vectorizer "
                   "with the same parameters fitted on train_df[\"text\"] only")),
    }


_leak_failures = {}


def _leak_hint(which):
    level = min(_leak_failures.get(which, 0), 1)
    _leak_failures[which] = _leak_failures.get(which, 0) + 1
    return tr(f"（第 {level + 1} 级提示）", f"(level-{level + 1} hint) ") + _leak_hints()[which][level]


def leak_fixed(test_ok, vec_ok, clf_ok, fixed_acc):
    """Planted-leak exercise, task 2: ck.leak_fixed(test_ok, vec_ok, clf_ok, fixed_acc).

    test_ok: the test set finally used for evaluation (DataFrame with text and label columns); vec_ok: the
    vectorizer of the fixed pipeline; clf_ok: the fixed classifier; fixed_acc: the test accuracy of clf_ok on test_ok.
    """
    name = tr("埋雷修复", "Leak fix")
    from sklearn.base import clone
    train_df, test_df = _leak_data_cached()
    if not (hasattr(test_ok, "columns") and {"text", "label"} <= set(test_ok.columns)):
        return report(name, False, tr("test_ok 应是最终用来评估的测试集 DataFrame（含 text 和 label 两列）",
                                      "test_ok should be the test-set DataFrame finally used for evaluation "
                                      "(with text and label columns)"))
    vocab = getattr(vec_ok, "vocabulary_", None)
    if not isinstance(vocab, dict):
        return report(name, False, tr("vec_ok 应是已经 fit 过的向量化器（有 vocabulary_ 属性）",
                                      "vec_ok should be a fitted vectorizer (with a vocabulary_ attribute)"))
    n_feat = getattr(clf_ok, "n_features_in_", None)
    if n_feat is None:
        return report(name, False, tr("clf_ok 应是已经 fit 过的分类器", "clf_ok should be a fitted classifier"))
    try:
        acc = float(fixed_acc)
    except (TypeError, ValueError):
        return report(name, False, tr(f"fixed_acc 应是一个数，实际是 {type(fixed_acc).__name__}",
                                      f"fixed_acc should be a number, got {type(fixed_acc).__name__}"))

    # (1) features
    step = tr(f"{name} · 检查 1/3", f"{name} · check 1/3")
    if n_feat != len(vocab):
        return report(step, False,
                      tr(f"分类器的输入有 {n_feat} 列，比向量化器的词表（{len(vocab)} 个词）多 {n_feat - len(vocab)} 列",
                         f"the classifier's input has {n_feat} columns, {n_feat - len(vocab)} more than the "
                         f"vectorizer's vocabulary ({len(vocab)} words)"),
                      _leak_hint("features"))
    report(step, True)

    # (2) test set
    step = tr(f"{name} · 检查 2/3", f"{name} · check 2/3")
    texts = test_ok["text"]
    foreign = int((~texts.isin(set(test_df["text"]))).sum())
    if foreign:
        return report(step, False, tr(f"test_ok 里有 {foreign} 条影评不属于给定的测试集",
                                      f"{foreign} reviews in test_ok are not from the given test set"),
                      tr("只能在给定的测试集上修改，不要换成别的数据",
                         "only modify the given test set; don't swap in other data"))
    train_texts = set(train_df["text"])
    overlap = int(texts.isin(train_texts).sum())
    if overlap:
        return report(step, False,
                      tr(f"test_ok 的 {len(test_ok)} 条样本中，仍有 {overlap} 条在训练集 train_df 里出现过",
                         f"of the {len(test_ok)} samples in test_ok, {overlap} still appear in the training set train_df"),
                      _leak_hint("test"))
    n_expected = int((~test_df["text"].isin(train_texts)).sum())
    if len(test_ok) != n_expected:
        return report(step, False,
                      tr(f"test_ok 只剩 {len(test_ok)} 条样本——删多了",
                         f"test_ok has only {len(test_ok)} samples left: you removed too many"),
                      tr("只去掉真正有问题的测试样本，其余测试样本都要保留",
                         "remove only the test samples that are actually a problem and keep all the others"))
    report(step, True)

    # (3) vectorizer
    step = tr(f"{name} · 检查 3/3", f"{name} · check 3/3")
    try:
        ref_vec = clone(vec_ok).fit(train_df["text"])
    except Exception as e:  # noqa: BLE001
        return report(step, False, tr(f"无法复制并重新拟合 vec_ok：{type(e).__name__}: {e}",
                                      f"could not clone and refit vec_ok: {type(e).__name__}: {e}"),
                      tr("vec_ok 请用 sklearn 的 TfidfVectorizer / CountVectorizer",
                         "use sklearn's TfidfVectorizer / CountVectorizer for vec_ok"))
    same = vocab == ref_vec.vocabulary_
    if same and hasattr(ref_vec, "idf_"):
        same = hasattr(vec_ok, "idf_") and np.allclose(vec_ok.idf_, ref_vec.idf_)
    if not same:
        return report(step, False,
                      tr(f"vec_ok 学到的词表 / idf 与'只看训练数据'时应得到的不一致"
                         f"（{len(vocab)} 个词 vs {len(ref_vec.vocabulary_)} 个词）",
                         f"the vocabulary / idf that vec_ok learned differs from what you get by looking at the "
                         f"training data only ({len(vocab)} words vs {len(ref_vec.vocabulary_)} words)"),
                      _leak_hint("vec"))
    report(step, True)

    # (4) accuracy
    try:
        actual = float(clf_ok.score(vec_ok.transform(texts), test_ok["label"]))
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"用 clf_ok、vec_ok 在 test_ok 上重算准确率时出错 {type(e).__name__}: {e}",
                                      f"error while recomputing the accuracy of clf_ok and vec_ok on test_ok: "
                                      f"{type(e).__name__}: {e}"))
    if abs(actual - acc) > 1e-6:
        return report(name, False, tr(f"fixed_acc（{acc:.4f}）与 clf_ok 在 test_ok 上的实际准确率（{actual:.4f}）不一致",
                                      f"fixed_acc ({acc:.4f}) does not match the actual accuracy of clf_ok on test_ok "
                                      f"({actual:.4f})"),
                      "fixed_acc = clf_ok.score(vec_ok.transform(test_ok[\"text\"]), test_ok[\"label\"])")
    ref = _leak_reference_acc()
    return report(name, abs(acc - ref) <= 0.01,
                  tr(f"三处都修好了，但准确率 {acc:.4f} 与参考实现相差超过 0.01",
                     f"all three leaks are fixed, but the accuracy {acc:.4f} is more than 0.01 away from the "
                     f"reference implementation"),
                  tr("只修泄漏，模型设置保持师兄原来的：TfidfVectorizer(min_df=2)、LogisticRegression(max_iter=1000)",
                     "fix only the leaks and keep your labmate's model settings: TfidfVectorizer(min_df=2), "
                     "LogisticRegression(max_iter=1000)"))


# ---------- homework ----------
def nb_lr_curve(results, sizes=NB_LR_SIZES, n_seeds=NB_LR_SEEDS):
    """Homework B: results[n] is an array of shape (10, 2); row s is (NB accuracy, LR accuracy) for seed s.

    The check recomputes two cells (n=50 seed 0; n=2000 seed 1, about 0.5 seconds) to catch "vocabulary fixed on
    all 5000 training reviews": done that way, the NB accuracy for n=50, seed 0 is 0.16 lower than the correct
    approach (for n=100, seed 0 it is only 0.004 lower, so that cell is not used).
    Then it checks the trend: NB leads by > 2 percentage points on average for n <= 200 and trails by > 2
    percentage points at n = 4000 (+0.066 and -0.035 on the dev machine). Logistic regression may differ by one or
    two test samples across platforms; tolerance 0.0025.
    """
    name = tr("NB vs LR 学习曲线", "NB vs LR learning curve")
    try:
        R = {int(n): np.asarray(results[n], dtype=float) for n in sizes}
    except (KeyError, IndexError, TypeError, ValueError):
        return report(name, False, tr(f"应传入字典：键为 {list(sizes)}，值为 ({n_seeds}, 2) 的数组（NB、LR 的测试准确率）",
                                      f"expected a dict with keys {list(sizes)} and ({n_seeds}, 2) arrays as values "
                                      f"(test accuracy of NB and LR)"))
    if any(r.shape != (n_seeds, 2) for r in R.values()):
        bad = [n for n, r in R.items() if r.shape != (n_seeds, 2)]
        return report(name, False, tr(f"每个 n 应有 {n_seeds} 个种子 × 2 个模型，n = {bad[0]} 的 shape 是 {R[bad[0]].shape}",
                                      f"each n should have {n_seeds} seeds × 2 models; for n = {bad[0]} the shape is "
                                      f"{R[bad[0]].shape}"),
                      tr("results[n] = np.array(rows)，rows 是 10 个 (nb_acc, lr_acc)",
                         "results[n] = np.array(rows), where rows holds 10 pairs (nb_acc, lr_acc)"))
    for n, seed in ((50, 0), (2000, 1)):
        if n not in R:
            continue
        ref = _nb_lr_cell(n, seed)
        got = R[n][seed]
        if np.allclose(got, ref, atol=0.0025):
            continue
        hint = tr("每个子集都要重新 fit 词表：vec = CountVectorizer(min_df=2)；X_sub = vec.fit_transform(子集文本)；"
                  "子集用 np.random.default_rng(seed).choice(len(train), size=n, replace=False)",
                  "refit the vocabulary on every subset: vec = CountVectorizer(min_df=2); "
                  "X_sub = vec.fit_transform(subset texts); draw the subset with "
                  "np.random.default_rng(seed).choice(len(train), size=n, replace=False)")
        if np.allclose(got[::-1], ref, atol=0.0025):
            hint = tr("两列的顺序反了：每一行应是 (NB 准确率, LR 准确率)",
                      "the two columns are swapped: each row should be (NB accuracy, LR accuracy)")
        elif np.allclose(got, _nb_lr_cell(n, seed, refit=False), atol=0.0025):
            hint = tr("词表是在全部 5000 条训练影评上 fit 的，只对子集做了 transform。部署时你只有这 n 条训练影评，"
                      "词表也只能从它们来：在每个子集上重新 fit CountVectorizer(min_df=2)",
                      "the vocabulary was fitted on all 5000 training reviews and the subset was only transformed. "
                      "In this scenario you only have these n training reviews, so the vocabulary can only come "
                      "from them: refit CountVectorizer(min_df=2) on every subset")
        return report(name, False, tr(f"n = {n}、种子 {seed} 的结果与参考实现不一致（容差 0.0025）",
                                      f"the result for n = {n}, seed {seed} does not match the reference "
                                      f"implementation (tolerance 0.0025)"), hint)
    small = np.mean([R[n][:, 0].mean() - R[n][:, 1].mean() for n in sizes if n <= 200])
    large = R[max(sizes)][:, 0].mean() - R[max(sizes)][:, 1].mean()
    return report(name, small > 0.02 and large < -0.02,
                  tr(f"趋势不对：n ≤ 200 时 NB − LR 平均 {small:+.3f}，n = {max(sizes)} 时 {large:+.3f}",
                     f"wrong trend: NB − LR averages {small:+.3f} for n ≤ 200 and is {large:+.3f} at n = {max(sizes)}"),
                  tr("检查每一行的顺序是否为 (NB, LR)，以及每个 n 是否都用了 10 个种子",
                     "check that every row is ordered (NB, LR) and that every n uses 10 seeds"))


def pca_dims_accuracy(accs):
    name = tr("PCA 维数 vs 准确率", "PCA dimensions vs accuracy")
    accs = np.asarray(accs, dtype=float).ravel()
    if accs.shape != (4,):
        return report(name, False, tr(f"应是 4 个准确率（维数 5/10/20/40），实际 shape {accs.shape}",
                                      f"expected 4 accuracies (dimensions 5/10/20/40), got shape {accs.shape}"))
    if not np.all(np.diff(accs) >= -0.005):
        return report(name, False, tr(f"保留的维数越多准确率应不降，实际 {np.round(accs, 3)}",
                                      f"accuracy should not drop as more dimensions are kept, got {np.round(accs, 3)}"),
                      tr("检查四次实验是否用了同一份 train_test_split(random_state=0, stratify=y) 的划分",
                         "check that all four runs use the same train_test_split(random_state=0, stratify=y) split"))
    exp = np.array(_pca_dims_accs())
    return report(name, np.allclose(accs, exp, atol=0.03),
                  tr(f"期望约 {np.round(exp, 3)}（容差 ±0.03），实际 {np.round(accs, 3)}",
                     f"expected about {np.round(exp, 3)} (tolerance ±0.03), got {np.round(accs, 3)}"),
                  tr("Pipeline(PCA(n_components=d, random_state=0), LogisticRegression(max_iter=2000))，"
                     "划分固定 train_test_split(random_state=0, stratify=y)",
                     "Pipeline(PCA(n_components=d, random_state=0), LogisticRegression(max_iter=2000)), "
                     "with the split fixed by train_test_split(random_state=0, stratify=y)"))
