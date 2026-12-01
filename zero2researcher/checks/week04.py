"""Week 4 self-checks. Usage: from zero2researcher.checks import week04 as ck; ck.gd_step(gd_step)

For function exercises, pass in the function you wrote itself (no parentheses), e.g. ck.numerical_derivative(num_derivative);
for numeric exercises, pass in the number you computed, e.g. ck.calhousing_r2_all(r2_all).
For the "work it out on paper first, then verify" questions (shape detective, one gradient-descent step on paper), a failure
only explains the method and doesn't print the expected value.
Checks whose names say "values only" can't detect a wrong method (e.g. scoring on the training set); compare your split
and fit against the lecture yourself.
The lecture S4 cell "the same measurement recorded twice" (np.linalg.solve on a duplicated column) has no self-check: its
result depends on the computer's linear algebra library (some raise an error, some return an arbitrary solution), and
both outcomes make sense.
"""
import functools

import numpy as np

from . import report, close, safe_call
from .. import tr


# ---------- reference implementation ----------
def _synthetic_data():
    """Exactly the same synthetic data as in the lecture/homework: y = 3x + 2 + noise, seed 42."""
    rng = np.random.default_rng(42)
    X = rng.uniform(-2, 2, size=(200, 1))
    y = 3 * X[:, 0] + 2 + rng.normal(0, 1, size=200)
    return X, y


def _small_data():
    X = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 0.0], [-2.0, 1.5], [1.0, 1.0]])
    y = np.array([4.0, 2.0, 1.0, -3.0, 2.5])
    return X, y


def _gradients(X, y, w, b):
    err = X @ w + b - y
    return 2 / len(y) * X.T @ err, 2 / len(y) * err.sum()


def _gd_step(X, y, w, b, lr):
    grad_w, grad_b = _gradients(X, y, w, b)
    return w - lr * grad_w, b - lr * grad_b


def _sklearn_params():
    from sklearn.linear_model import LinearRegression
    X, y = _synthetic_data()
    m = LinearRegression().fit(X, y)
    return float(m.coef_[0]), float(m.intercept_)


def _ols_cases():
    """Two test cases for the normal equation: one 5×2, and one 40×3 whose columns have nonzero means
    (forgetting the column of ones then gives a clearly different solution)."""
    rng = np.random.default_rng(0)
    X1, y1 = _small_data()
    X2 = rng.normal(3.0, 2.0, size=(40, 3))
    y2 = X2 @ np.array([1.5, -2.0, 0.5]) + 4.0 + rng.normal(0, 0.1, 40)
    return [(X1, y1), (X2, y2)]


def _lstsq_wb(X, y):
    A = np.column_stack([X, np.ones(len(X))])
    theta = np.linalg.lstsq(A, y, rcond=None)[0]
    return theta[:-1], theta[-1]


def _ridge_wb(X, y, lam):
    """Reference answer: after centering, solve (XcᵀXc + λI) w = Xcᵀ(y − ȳ); the intercept is not penalized.
    Matches sklearn Ridge(alpha=λ)."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc = X - x_mean
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - y_mean))
    return w, y_mean - x_mean @ w


@functools.lru_cache(maxsize=1)
def _calhousing_std_cached():
    """Same as lecture S4: 75/25 split (random_state=42), standardized with the training set's mean and std.
    Returns (X_std, y_raw)."""
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    housing = fetch_california_housing(as_frame=True)
    X_train, _, y_train, _ = train_test_split(housing.data, housing.target, test_size=0.25, random_state=42)
    X_raw, y_raw = X_train.to_numpy(), y_train.to_numpy()
    X_std = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
    X_std.flags.writeable = False
    y_raw.flags.writeable = False
    return X_std, y_raw


def _gd_train(X, y, lr, n_iters):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(n_iters):
        w, b = _gd_step(X, y, w, b, lr)
    return w, b


def _as_wb(got, name):
    """Turn the learner's (w, b) into (1-D array, float); return None on failure."""
    try:
        w, b = got
        return np.ravel(np.asarray(w, dtype=float)), float(np.ravel(np.asarray(b, dtype=float))[0])
    except (TypeError, ValueError, IndexError):
        report(name, False, tr("应返回 (w, b) 两个值：w 是长度为特征数的数组，b 是一个数",
                               "should return two values (w, b): w is an array with one entry per feature, b is a number"))
        return None


def _a_number(x):
    return tr(f"应传入一个数，实际是 {type(x).__name__}", f"pass in a number, got {type(x).__name__}")


def _w_length(n_exp, n_got):
    return tr(f"w 的长度应为 {n_exp}（特征数），实际 {n_got}",
              f"w should have length {n_exp} (the number of features), got {n_got}")


# ---------- S1 · math workshop ----------
def dot(fn):
    name = "my_dot"
    rng = np.random.default_rng(0)
    cases = [(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))]
    cases += [(rng.normal(size=5), rng.normal(size=5)) for _ in range(2)]
    for a, b in cases:
        ok, got = safe_call(name, fn, a, b)
        if not ok:
            return False
        if not close(got, float(np.dot(a, b)), tol=1e-8):
            return report(name, False, tr(f"my_dot({np.round(a, 2)}, {np.round(b, 2)}) "
                                          f"期望 {np.dot(a, b):.4f}，实际 {got}",
                                          f"my_dot({np.round(a, 2)}, {np.round(b, 2)}): "
                                          f"expected {np.dot(a, b):.4f}, got {got}"),
                          tr("对应位置相乘再求和：total += x * y",
                             "multiply matching positions, then add them up: total += x * y"))
    return report(name, True)


def numerical_derivative(fn):
    name = "num_derivative"
    cases = [(lambda t: t ** 2, 3.0, 6.0),
             (np.sin, 0.5, float(np.cos(0.5))),
             (lambda t: 5 * t + 1, -2.0, 5.0)]
    for f, x, exp in cases:
        ok, got = safe_call(name, fn, f, x)
        if not ok:
            return False
        if not close(got, exp, tol=1e-3):
            return report(name, False, tr(f"在 x={x} 处期望 ≈{exp:.4f}，实际 {got}",
                                          f"at x={x}: expected ≈{exp:.4f}, got {got}"),
                          tr("(f(x + h) - f(x - h)) / (2 * h)，h 取 1e-5 左右",
                             "(f(x + h) - f(x - h)) / (2 * h), with h around 1e-5"))
    return report(name, True)


def shape_Xw(shape):
    """Exercise 1.1: the shape of X with shape (6, 3) times w with shape (3,)."""
    name = tr("shape 侦探", "Shape detective")
    rng = np.random.default_rng(0)
    exp = (rng.normal(size=(6, 3)) @ rng.normal(size=3)).shape
    try:
        got = tuple(int(d) for d in shape)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个 shape 元组，实际是 {shape!r}", f"pass in a shape tuple, got {shape!r}"),
                      "(X @ w).shape")
    return report(name, got == exp, tr(f"实际 {got}，与正确答案不符", f"got {got}, which isn't the correct answer"),
                  tr("对照讲义里的 shape 规则：A @ B 要求 A 的最后一维等于 B 的第一维，这一维在结果里被'消掉'",
                     "check the shape rule in the lecture: A @ B requires A's last dimension to equal B's first "
                     "dimension, and that dimension is 'consumed' in the result"))


# ---------- S2 · loss ----------
def mse_loss(fn):
    name = "mse_loss"
    cases = [(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 5.0]), 5 / 3),
             (np.array([0.0, 0.0]), np.array([2.0, -2.0]), 4.0),
             (np.array([1.5]), np.array([1.5]), 0.0)]
    for y_hat, y, exp in cases:
        ok, got = safe_call(name, fn, y_hat, y)
        if not ok:
            return False
        if not close(got, exp, tol=1e-8):
            return report(name, False, tr(f"mse_loss({y_hat}, {y}) 期望 {exp:.4f}，实际 {got}",
                                          f"mse_loss({y_hat}, {y}): expected {exp:.4f}, got {got}"),
                          tr("np.mean((y_hat - y) ** 2)：残差平方的平均",
                             "np.mean((y_hat - y) ** 2): the mean of the squared residuals"))
    return report(name, True)


# ---------- S3 · gradient descent ----------
def gd_step(fn):
    name = "gd_step"
    X, y = _small_data()
    w0, b0, lr = np.array([0.1, -0.2]), 0.3, 0.05
    ok, got = safe_call(name, fn, X.copy(), y.copy(), w0.copy(), b0, lr)
    if not ok:
        return False
    try:
        w1, b1 = got
        w1 = np.ravel(np.asarray(w1, dtype=float))
        b1 = float(b1)
    except (TypeError, ValueError):
        return report(name, False, tr("应返回更新后的 (w_new, b_new) 两个值",
                                      "should return the two updated values (w_new, b_new)"))
    exp_w, exp_b = _gd_step(X, y, w0, b0, lr)
    wrong_w, wrong_b = _gd_step(X, y, w0, b0, -lr)
    if np.allclose(w1, wrong_w, atol=1e-6) and close(b1, wrong_b, tol=1e-6):
        return report(name, False, tr("参数朝梯度的正方向走了：越更新离最优越远",
                                      "the parameters moved in the direction of the gradient: "
                                      "each update takes them further from the optimum"),
                      tr("更新是减号：w - lr * grad_w，b - lr * grad_b",
                         "the update uses a minus sign: w - lr * grad_w, b - lr * grad_b"))
    ok2 = w1.shape == exp_w.shape and np.allclose(w1, exp_w, atol=1e-6) and close(b1, exp_b, tol=1e-6)
    return report(name, ok2, tr("数值与参考实现不一致（容差 1e-6）",
                                "the values don't match the reference implementation (tolerance 1e-6)"),
                  tr("y_hat = X @ w + b；grad_w = 2/n * X.T @ (y_hat - y)；grad_b = 2/n * np.sum(y_hat - y)",
                     "y_hat = X @ w + b; grad_w = 2/n * X.T @ (y_hat - y); grad_b = 2/n * np.sum(y_hat - y)"))


def one_gd_step(grad, w1):
    """Exercise S2: x = [1, 2, 3], y = [2, 4, 6], y_hat = w * x; take one step from w = 0 with lr = 0.1."""
    name = tr("一步梯度下降", "One gradient-descent step")
    x, y, w0, lr = np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0]), 0.0, 0.1
    exp_grad = float(np.mean(2 * (w0 * x - y) * x))
    exp_w1 = w0 - lr * exp_grad
    if not close(grad, exp_grad):
        hint = tr("w = 0 时 y_hat 全是 0，残差 y_hat - y 就是 -y；逐项乘 2、乘 x，再取平均",
                  "with w = 0, y_hat is all zeros, so the residual y_hat - y is just -y; "
                  "multiply each entry by 2 and by x, then take the mean")
        try:
            if close(-float(grad), exp_grad):
                hint = tr("符号反了：残差是 y_hat - y（预测减真实），不是 y - y_hat",
                          "the sign is flipped: the residual is y_hat - y (prediction minus truth), not y - y_hat")
        except (TypeError, ValueError):
            pass
        return report(name, False, tr(f"梯度 {grad} 不对", f"the gradient {grad} is wrong"), hint)
    return report(name, close(w1, exp_w1), tr(f"梯度对了，但一步后的 w = {w1} 不对",
                                              f"the gradient is right, but w = {w1} after one step is wrong"),
                  tr("更新规则：w1 = w0 - lr * grad（往梯度的反方向走）",
                     "update rule: w1 = w0 - lr * grad (step against the gradient)"))


def fitted_params(w, b):
    name = tr("训练得到的 (w, b)", "Trained (w, b)")
    exp_w, exp_b = _sklearn_params()
    try:
        w_val = float(np.ravel(np.asarray(w, dtype=float))[0])
        b_val = float(np.ravel(np.asarray(b, dtype=float))[0])
    except (TypeError, ValueError, IndexError):
        return report(name, False, tr("应传入训练后的 w 和 b（数或长度为 1 的数组）",
                                      "pass in the trained w and b (numbers or arrays of length 1)"))
    # Course requirement: the gradient-descent solution differs from sklearn's by < 1e-3 (absolute error).
    # Training with lr=0.1 for 200 steps gives a measured difference of 8.9e-16.
    ok = abs(w_val - exp_w) < 1e-3 and abs(b_val - exp_b) < 1e-3
    return report(name, ok, tr(f"与 sklearn 的解（w≈{exp_w:.4f}, b≈{exp_b:.4f}）相差超过 1e-3，"
                               f"实际 w={w_val:.4f}, b={b_val:.4f}",
                               f"differs from sklearn's solution (w≈{exp_w:.4f}, b≈{exp_b:.4f}) by more than 1e-3; "
                               f"got w={w_val:.4f}, b={b_val:.4f}"),
                  tr("用讲义的合成数据（种子 42）从 w=0, b=0 出发，lr=0.1 训练 200 步；"
                     "迭代步数不够（还没收敛）也会不通过",
                     "use the lecture's synthetic data (seed 42), start from w=0, b=0, and train for 200 steps "
                     "with lr=0.1; too few iterations (not yet converged) also fails"))


def normal_equation(fn):
    """Lecture S3: normal_equation(X, y) solves (AᵀA)θ = Aᵀy (A = [X, 1]) and returns (w, b)."""
    name = "normal_equation"
    for X, y in _ols_cases():
        ok, got = safe_call(name, fn, X.copy(), y.copy())
        if not ok:
            return False
        wb = _as_wb(got, name)
        if wb is None:
            return False
        w, b = wb
        exp_w, exp_b = _lstsq_wb(X, y)
        if w.shape == (exp_w.shape[0] + 1,):
            return report(name, False, _w_length(exp_w.shape[0], w.shape[0]),
                          tr("解出的 theta 最后一个元素是截距：w = theta[:-1]，b = theta[-1]",
                             "the last element of the solved theta is the intercept: w = theta[:-1], b = theta[-1]"))
        if w.shape != exp_w.shape:
            return report(name, False, _w_length(exp_w.shape[0], w.shape[0]))
        if np.allclose(w, exp_w, atol=1e-8) and abs(b - exp_b) < 1e-8:
            continue
        hint = tr("A = np.column_stack([X, np.ones(len(X))])；theta = np.linalg.solve(A.T @ A, A.T @ y)",
                  "A = np.column_stack([X, np.ones(len(X))]); theta = np.linalg.solve(A.T @ A, A.T @ y)")
        if np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-6):
            hint = tr("解出的是'没有截距'的直线：在 X 右边拼一列 1，截距才会和 w 一起被解出来",
                      "you solved for a line 'without an intercept': append a column of ones to the right of X "
                      "so the intercept is solved together with w")
        return report(name, False, tr("与最小二乘的解不一致（容差 1e-8）",
                                      "doesn't match the least-squares solution (tolerance 1e-8)"), hint)
    return report(name, True)


# ---------- S4 · California Housing ----------
def calhousing_r2_single(r2):
    name = tr("CalHousing 单特征 R²（只核对数值）", "CalHousing single-feature R² (values only)")
    try:
        r2 = float(r2)
    except (TypeError, ValueError):
        return report(name, False, _a_number(r2))
    return report(name, 0.40 <= r2 <= 0.52, tr(f"应在 0.40–0.52 之间，实际 {r2:.4f}",
                                               f"should be between 0.40 and 0.52, got {r2:.4f}"),
                  tr("只用 MedInc 一列；75/25 划分（random_state=42），训练集拟合、测试集打分",
                     "use only the MedInc column; 75/25 split (random_state=42), fit on the training set, "
                     "score on the test set"))


def calhousing_r2_all(r2):
    name = tr("CalHousing 全特征 R²（只核对数值）", "CalHousing all-features R² (values only)")
    try:
        r2 = float(r2)
    except (TypeError, ValueError):
        return report(name, False, _a_number(r2))
    return report(name, 0.55 <= r2 <= 0.63, tr(f"应在 0.55–0.63 之间，实际 {r2:.4f}",
                                               f"should be between 0.55 and 0.63, got {r2:.4f}"),
                  tr("全部 8 个特征；75/25 划分（random_state=42），训练集拟合、测试集打分",
                     "all 8 features; 75/25 split (random_state=42), fit on the training set, score on the test set"))


def calhousing_normal_eq(w, b):
    """Lecture S4 three-way reconciliation: (w, b) solved with the normal equation on the standardized training set X_std."""
    name = tr("CalHousing 正规方程", "CalHousing normal equation")
    wb = _as_wb((w, b), name)
    if wb is None:
        return False
    w, b = wb
    if w.shape != (8,):
        return report(name, False, tr(f"w 应有 8 个系数（每个特征一个），实际 {w.shape[0]} 个",
                                      f"w should have 8 coefficients (one per feature), got {w.shape[0]}"),
                      "w_ne_h, b_ne_h = normal_equation(X_std, y_raw)")
    from sklearn.linear_model import LinearRegression
    X_std, y_raw = _calhousing_std_cached()
    ref = LinearRegression().fit(X_std, y_raw)
    gap = max(np.abs(w - ref.coef_).max(), abs(b - ref.intercept_))
    if gap < 1e-6:
        return report(name, True)
    hint = tr("在标准化后的训练集上解：normal_equation(X_std, y_raw)（X_std 用训练集的均值和标准差）",
              "solve on the standardized training set: normal_equation(X_std, y_raw) "
              "(X_std uses the training set's mean and std)")
    w_gd, b_gd = _gd_train(X_std, y_raw, 0.1, 200)
    if max(np.abs(w - w_gd).max(), abs(b - b_gd)) < 1e-3:
        hint = tr("这是还没收敛的梯度下降（lr=0.1、200 步）给出的系数：测试 R² 已经一样，系数还差约 0.06。"
                  "这一格要的是正规方程直接解出的 (w, b)",
                  "these are the coefficients from gradient descent that hasn't converged yet (lr=0.1, 200 steps): "
                  "the test R² is already the same, but the coefficients are still off by about 0.06. "
                  "This cell wants the (w, b) solved directly by the normal equation")
    else:
        from sklearn.datasets import fetch_california_housing
        from sklearn.model_selection import train_test_split
        housing = fetch_california_housing(as_frame=True)
        X_train, _, y_train, _ = train_test_split(housing.data, housing.target, test_size=0.25, random_state=42)
        raw = LinearRegression().fit(X_train, y_train)
        if np.allclose(w, raw.coef_, atol=1e-6):
            hint = tr("这是在原始（未标准化）特征上拟合的系数；这一格用标准化后的 X_std",
                      "these coefficients were fitted on the raw (unstandardized) features; "
                      "this cell uses the standardized X_std")
    return report(name, False, tr(f"与 LinearRegression 在 X_std 上的解相差 {gap:.2e}（容差 1e-6）",
                                  f"differs from LinearRegression's solution on X_std by {gap:.2e} (tolerance 1e-6)"),
                  hint)


def ridge_closed_form(fn):
    """Lecture S4: ridge_closed_form(X, y, lam) centers first (the intercept is not penalized) and returns (w, b);
    it should match sklearn Ridge(alpha=lam)."""
    from sklearn.linear_model import Ridge
    name = "ridge_closed_form"
    rng = np.random.default_rng(1)
    X = rng.normal(2.0, 1.5, size=(30, 4))                      # nonzero means: a mishandled intercept shows up
    y = X @ np.array([1.0, 0.0, -2.0, 0.5]) + 3.0 + rng.normal(0, 0.5, 30)
    X_dup = np.column_stack([X, X[:, 0]])                       # duplicated column: XᵀX is singular, Ridge still has a unique solution
    for XX, lam in [(X, 0.5), (X, 10.0), (X_dup, 1.0)]:
        ok, got = safe_call(name, fn, XX.copy(), y.copy(), lam)
        if not ok:
            return False
        wb = _as_wb(got, name)
        if wb is None:
            return False
        w, b = wb
        ref = Ridge(alpha=lam).fit(XX, y)
        if w.shape == ref.coef_.shape and np.allclose(w, ref.coef_, atol=1e-6) and abs(b - ref.intercept_) < 1e-6:
            continue
        if w.shape != ref.coef_.shape:
            return report(name, False, _w_length(ref.coef_.shape[0], w.shape[0]),
                          tr("截距单独返回：return w, b", "return the intercept separately: return w, b"))
        hint = tr("先中心化：Xc = X - X.mean(axis=0)；w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ (y - y.mean()))；"
                  "b = y.mean() - X.mean(axis=0) @ w",
                  "center first: Xc = X - X.mean(axis=0); "
                  "w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ (y - y.mean())); "
                  "b = y.mean() - X.mean(axis=0) @ w")
        A = np.column_stack([XX, np.ones(len(XX))])
        theta_pen = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
        Xc = XX - XX.mean(axis=0)
        n = len(y)
        w_mean = np.linalg.solve(Xc.T @ Xc / n + lam * np.eye(XX.shape[1]), Xc.T @ (y - y.mean()) / n)
        if np.allclose(w, theta_pen[:-1], atol=1e-6):
            hint = tr("截距也被惩罚了：拼一列 1 再加 lam·I，会把 b 往 0 拉。sklearn 的 Ridge 不惩罚截距——"
                      "先中心化，最后单独算 b",
                      "the intercept got penalized too: appending a column of ones and then adding lam·I pulls b "
                      "toward 0. sklearn's Ridge doesn't penalize the intercept: center first, and compute b "
                      "separately at the end")
        elif np.allclose(w, w_mean, atol=1e-6):
            hint = tr("你用的是'平均'损失（相当于把 λ 放大了 n 倍）；sklearn 的 Ridge 用平方和：Xc.T @ Xc + lam * I",
                      "you used the 'mean' loss (which is like multiplying λ by n); sklearn's Ridge uses the sum "
                      "of squares: Xc.T @ Xc + lam * I")
        return report(name, False, tr(f"与 sklearn Ridge(alpha={lam}) 不一致（容差 1e-6）",
                                      f"doesn't match sklearn Ridge(alpha={lam}) (tolerance 1e-6)"), hint)
    return report(name, True)


def ridge_path(lams, norms):
    """Exercise S4 (optional): how the norm ‖w‖ of the Ridge coefficients changes with λ on the
    standardized California Housing features.

    Only ‖w‖ is checked: every column of X_std is already centered, so the "intercept penalized too"
    version (A.T @ A + lam * I) changes only b, not w, and can't be caught here; intercept mistakes are
    handled by ck.ridge_closed_form in lecture S4 (which specifically detects "λI added to the intercept too")."""
    name = tr("Ridge 系数路径", "Ridge coefficient path")
    try:
        lams = np.ravel(np.asarray(lams, dtype=float))
        norms = np.ravel(np.asarray(norms, dtype=float))
    except (TypeError, ValueError):
        return report(name, False, tr("应传入 lams 和对应的 ‖w‖ 两个数组：ck.ridge_path(lams, norms)",
                                      "pass in two arrays, lams and the matching ‖w‖: ck.ridge_path(lams, norms)"))
    if lams.shape != norms.shape or lams.size < 2:
        return report(name, False, tr(f"lams 与 norms 应一样长（至少 2 个），实际 {lams.shape} 与 {norms.shape}",
                                      f"lams and norms should have the same length (at least 2), "
                                      f"got {lams.shape} and {norms.shape}"),
                      tr("norms = np.linalg.norm(coefs, axis=1)：每个 λ 一个范数",
                         "norms = np.linalg.norm(coefs, axis=1): one norm per λ"))
    if np.any(np.diff(lams) <= 0):
        return report(name, False, tr("lams 应从小到大排列", "lams should be sorted from small to large"),
                      "lams = np.logspace(-2, 5, 50)")
    if np.any(np.diff(norms) > 1e-12 * max(1.0, norms.max())):
        return report(name, False, tr("‖w‖ 应随 λ 增大而单调不增，实际有上升的地方",
                                      "‖w‖ should never increase as λ grows, but it goes up somewhere"),
                      tr("检查每个 λ 是否都用同一份 X_std、y_raw，以及惩罚项是否写成 lam * np.eye(d)",
                         "check that every λ uses the same X_std and y_raw, and that the penalty is written "
                         "as lam * np.eye(d)"))
    X_std, y_raw = _calhousing_std_cached()
    ref = np.array([np.linalg.norm(_ridge_wb(X_std, y_raw, lam)[0]) for lam in lams])
    bad = np.where(~np.isclose(norms, ref, rtol=1e-6, atol=1e-10))[0]
    if bad.size:
        i = bad[0]
        return report(name, False, tr(f"λ = {lams[i]:.3g} 时 ‖w‖ 应约为 {ref[i]:.4f}，实际 {norms[i]:.4f}",
                                      f"at λ = {lams[i]:.3g}, ‖w‖ should be about {ref[i]:.4f}, got {norms[i]:.4f}"),
                      tr("数据用讲义的 X_std（训练集标准化）与 y_raw；Ridge 用平方和损失、截距不惩罚",
                         "use the lecture's X_std (standardized on the training set) and y_raw; Ridge uses the "
                         "sum-of-squares loss and doesn't penalize the intercept"))
    return report(name, True)
