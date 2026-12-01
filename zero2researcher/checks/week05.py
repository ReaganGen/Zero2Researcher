"""Week 5 self-checks. Usage: from zero2researcher.checks import week05 as ck; ck.titanic_lr_f1(lr_f1)

Most checks take the number you computed directly (e.g. ck.wrong_cv_error(wrong_err)).
Experiments that involve randomness (cross-validation, the ESL re-enactment) are checked against a reasonable range,
not required to match the reference implementation exactly.
Checks whose names say "values only" can't detect a wrong method (e.g. preprocessing outside CV barely changes the
score on Titanic); compare your split and fit against the lecture yourself. ck.titanic_cv_scores is the exception: it
also checks your Pipeline and the X you gave to CV.
"""
import numpy as np

from . import report, close, safe_call
from .. import data, tr


# ---------- reference implementation ----------
_Y_TRUE = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
_Y_PRED = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0]


def _confusion():
    tp = sum(1 for t, p in zip(_Y_TRUE, _Y_PRED) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(_Y_TRUE, _Y_PRED) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(_Y_TRUE, _Y_PRED) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(_Y_TRUE, _Y_PRED) if t == 0 and p == 0)
    return tp, fp, fn, tn


# Exactly the same imbalanced data as the 05_lecture section "When accuracy lies". With class_sep=1.0 the two
# classes overlap: logistic regression's test accuracy of 0.950 exactly equals the majority-class baseline, and
# minority-class recall is only 0.28 (with class_sep=1.5 the classes are almost linearly separable, minority-class
# recall is 0.96, and the demo can't show "accuracy failing").
_IMB_KW = dict(n_samples=2000, n_features=2, n_informative=2, n_redundant=0,
               n_clusters_per_class=1, weights=[0.95, 0.05], flip_y=0, class_sep=1.0,
               random_state=42)


def _imbalanced_data():
    from sklearn.datasets import make_classification
    return make_classification(**_IMB_KW)


def _majority_acc():
    _, y = _imbalanced_data()
    return max(np.bincount(y)) / len(y)


def _imbalanced_lr_metrics():
    """Reference result of that lecture cell: (accuracy, minority recall, majority recall, macro-F1, ROC-AUC)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    X, y = _imbalanced_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=42, stratify=y)
    clf = LogisticRegression().fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return (accuracy_score(yte, pred), recall_score(yte, pred, pos_label=1),
            recall_score(yte, pred, pos_label=0), f1_score(yte, pred, average="macro"),
            roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))


def _titanic_Xy():
    df = data.load_titanic()
    X = df[["pclass", "age", "fare"]].copy()
    X["sex"] = (df["sex"] == "female").astype(int)
    return X, df["survived"]


def _lr_pipe():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000))


def _rf_pipe():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=100, random_state=42))


def _cv():
    from sklearn.model_selection import StratifiedKFold
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def _flat_steps(est):
    """Flatten a Pipeline (possibly nested, possibly containing a ColumnTransformer) into a list of step objects."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    if isinstance(est, Pipeline):
        return [s for _, step in est.steps for s in _flat_steps(step)]
    if isinstance(est, ColumnTransformer):
        return [s for _, tf, _ in est.transformers for s in _flat_steps(tf)]
    return [est]


def _is_imputer(step):
    return type(step).__module__.startswith("sklearn.impute")


def _is_scaler(step):
    return type(step).__module__.startswith("sklearn.preprocessing") and type(step).__name__.endswith("Scaler")


# GroupKFold exercise (05_exercises E5): 30 mice × 8 technical-replicate wells; labels are assigned per mouse
# and unrelated to the readout
def _mice_data(seed=2027):
    rng = np.random.default_rng(seed)
    mouse_label = rng.permutation(np.array([0, 1] * 15))
    mouse_profile = rng.normal(0, 1, size=(30, 4))
    mouse_id = np.repeat(np.arange(30), 8)
    X = mouse_profile[mouse_id] + rng.normal(0, 0.3, size=(240, 4))
    return X, mouse_label[mouse_id], mouse_id


def _group_split_accs():
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    X, y, groups = _mice_data()
    knn = KNeighborsClassifier(n_neighbors=5)
    by_record = cross_val_score(knn, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    by_group = cross_val_score(knn, X, y, cv=GroupKFold(5, shuffle=True, random_state=0),
                               groups=groups).mean()
    return by_record, by_group


def _titanic_cv_scores(pipe=None, scoring="accuracy"):
    from sklearn.model_selection import cross_val_score
    X, y = _titanic_Xy()
    return cross_val_score(pipe if pipe is not None else _lr_pipe(), X, y,
                           cv=_cv(), scoring=scoring)


# Bias-variance decomposition (05_lecture S3): the setup is adapted from the scikit-learn example
# plot_bias_variance.py (BSD-3-Clause). The true function, 50 training sets × 50 points, and 1000 test points ×
# 50 noise draws are copied as is; random numbers use default_rng instead, and the decomposition is vectorized.
_BV_REPEAT, _BV_TRAIN, _BV_TEST = 50, 50, 1000


def _bv_f(x):
    x = np.ravel(x)
    return np.exp(-x ** 2) + 1.5 * np.exp(-(x - 2) ** 2)


def _bv_datasets(noise=0.1, seed=0):
    """Exactly the same as the lecture's make_datasets: returns (train_sets, X_test, y_test)."""
    rng = np.random.default_rng(seed)
    train_sets = []
    for _ in range(_BV_REPEAT):
        x = rng.uniform(-5, 5, _BV_TRAIN)
        train_sets.append((x.reshape(-1, 1), _bv_f(x) + rng.normal(0, noise, _BV_TRAIN)))
    x_test = np.sort(rng.uniform(-5, 5, _BV_TEST)).reshape(-1, 1)
    y_test = _bv_f(x_test)[:, None] + rng.normal(0, noise, (_BV_TEST, _BV_REPEAT))
    return train_sets, x_test, y_test


def _decompose(y_predict, y_test, f_test):
    error = np.mean((y_test[:, :, None] - y_predict[:, None, :]) ** 2)   # every noisy y × every model, all pairs
    bias2 = np.mean((f_test - y_predict.mean(axis=1)) ** 2)              # compared with the true function, not the noisy y
    var = np.mean(y_predict.var(axis=1))                                 # ddof=0, as in the sklearn example
    noise = np.mean(y_test.var(axis=1))
    return error, bias2, var, noise


def _bv_models():
    from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor
    return {
        "Tree": lambda i: DecisionTreeRegressor(random_state=0),
        "Bagging(Tree)": lambda i: BaggingRegressor(DecisionTreeRegressor(), n_estimators=10, random_state=i),
        "RandomForest": lambda i: RandomForestRegressor(n_estimators=100, random_state=i),
    }


def _bv_results(seed=0, noise=0.1):
    """Reference result of that lecture cell: {"Tree": (error, bias², variance, noise), ...}."""
    train_sets, X_test, y_test = _bv_datasets(noise, seed)
    out = {}
    for name, make_model in _bv_models().items():
        preds = np.column_stack([make_model(i).fit(Xt, yt).predict(X_test)
                                 for i, (Xt, yt) in enumerate(train_sets)])
        out[name] = _decompose(preds, y_test, _bv_f(X_test))
    return out


def _in_range(name, value, lo, hi, hint=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(value).__name__}",
                                      f"pass in a number, got {type(value).__name__}"))
    return report(name, lo <= v <= hi,
                  tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}", f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


def _runtime_error(e):
    return tr(f"运行时出错 {type(e).__name__}: {e}", f"error while running: {type(e).__name__}: {e}")


# ---------- lecture ----------
def imbalanced_majority_acc(acc):
    # The lecture asks you to "think first, then compute", so a failure only explains the method and
    # doesn't print the expected value
    return report(tr("多数类基线准确率", "Majority-class baseline accuracy"), close(acc, _majority_acc(), tol=5e-3),
                  tr(f"实际 {acc}，与参考答案不符", f"got {acc}, which doesn't match the reference answer"),
                  tr("什么都不学、全部预测多数类时，准确率就是多数类样本占全部样本的比例",
                     "if you learn nothing and predict the majority class for everything, the accuracy is the "
                     "fraction of all samples that belong to the majority class"))


def confusion_values(tp, fp, fn, tn):
    exp = _confusion()
    got = (tp, fp, fn, tn)
    wrong = [n for n, g, e in zip(("TP", "FP", "FN", "TN"), got, exp) if g != e]
    return report(tr("混淆矩阵手算", "Confusion matrix by hand"), got == exp,
                  tr(f"{'、'.join(wrong)} 数得不对（实际传入 (TP, FP, FN, TN) = {got}）",
                     f"{', '.join(wrong)} miscounted (you passed (TP, FP, FN, TN) = {got})"),
                  tr("逐个对比 y_true 和 y_pred：真实为 1 且预测为 1 的是 TP，真实为 0 但预测为 1 的是 FP；"
                     "四个数加起来应等于样本总数",
                     "compare y_true and y_pred one by one: true 1 and predicted 1 is a TP, true 0 but predicted 1 "
                     "is an FP; the four numbers should add up to the total number of samples"))


def titanic_cv_scores(scores, pipe=None, X=None):
    """Check the Titanic 5-fold CV: ck.titanic_cv_scores(scores, pipe, X).

    Looking at the scores alone can't catch "impute/standardize on all the data first, then run CV": on
    Titanic that leak barely changes the score (0.789 vs 0.788). So we also check that (1) the pipe given to
    CV is a Pipeline and contains both the imputation and the scaling; (2) the X given to CV is still the raw
    features with missing values (not imputed outside CV); (3) these 5 scores really were computed by pipe on
    X with StratifiedKFold(5, shuffle=True, random_state=42).
    """
    name = tr("Titanic 5 折 CV", "Titanic 5-fold CV")
    cv_hint = "cross_val_score(pipe, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))"
    try:
        scores = np.asarray(scores, dtype=float)
    except (TypeError, ValueError):
        return report(name, False, tr("scores 应是 cross_val_score 返回的 5 个分数",
                                      "scores should be the 5 scores returned by cross_val_score"), cv_hint)
    if scores.shape != (5,):
        return report(name, False, tr(f"应是 5 个分数，实际 shape {scores.shape}",
                                      f"should be 5 scores, got shape {scores.shape}"), cv_hint)
    if pipe is None or X is None:
        return report(name, False, tr("请把交给 cross_val_score 的 Pipeline 和 X 也传进来：ck.titanic_cv_scores(scores, pipe, X)",
                                      "please also pass in the Pipeline and X you gave to cross_val_score: "
                                      "ck.titanic_cv_scores(scores, pipe, X)"),
                      tr("只看分数分辨不出预处理是否放在了 CV 外，所以自查要看你的 Pipeline 和 X",
                         "the scores alone can't show whether preprocessing happened outside CV, so the "
                         "self-check needs to see your Pipeline and X"))
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    leak_note = tr("分数可能看起来没问题，但这正是本节要防的泄漏——它在 Titanic 上几乎不改变分数，只看分数抓不到",
                   " The scores may look fine, but this is exactly the leak this section guards against: on "
                   "Titanic it barely changes the score, so looking at the scores alone can't catch it.")
    if not isinstance(pipe, Pipeline):
        return report(name, False, tr(f"pipe 应是 Pipeline（make_pipeline(...) 的结果），实际是 {type(pipe).__name__}",
                                      f"pipe should be a Pipeline (the result of make_pipeline(...)), "
                                      f"got {type(pipe).__name__}"),
                      tr("把 SimpleImputer、StandardScaler 和 LogisticRegression 一起装进 make_pipeline，"
                         "再把整个 Pipeline 交给 cross_val_score。",
                         "put SimpleImputer, StandardScaler, and LogisticRegression together in make_pipeline, "
                         "then give the whole Pipeline to cross_val_score.") + leak_note)
    steps = _flat_steps(pipe)[:-1]   # the last step is the model
    if not any(_is_imputer(s) for s in steps) or not any(_is_scaler(s) for s in steps):
        missing = [n for n, ok in ((tr("填充（SimpleImputer）", "imputation (SimpleImputer)"),
                                    any(_is_imputer(s) for s in steps)),
                                   (tr("标准化（StandardScaler）", "standardization (StandardScaler)"),
                                    any(_is_scaler(s) for s in steps))) if not ok]
        return report(name, False, tr(f"Pipeline 里缺少 {'、'.join(missing)} 这一步",
                                      f"the Pipeline is missing the step(s): {', '.join(missing)}"),
                      tr("填充和标准化都要放进 Pipeline、排在模型前面，才能保证每一折只用训练折去 fit 它们。",
                         "imputation and standardization both have to go into the Pipeline, before the model; "
                         "only then is each fold guaranteed to fit them on its training folds alone.") + leak_note)
    Xref, yref = _titanic_Xy()
    try:
        n_rows, n_nan = len(X), int(np.isnan(np.asarray(X, dtype=float)).sum())
    except (TypeError, ValueError):
        return report(name, False, tr("X 应是交给 cross_val_score 的特征表（DataFrame 或数组）",
                                      "X should be the feature table you gave to cross_val_score (a DataFrame or an array)"))
    if n_rows != len(yref):
        return report(name, False, tr(f"X 应有 {len(yref)} 行（全部乘客），实际 {n_rows} 行",
                                      f"X should have {len(yref)} rows (all passengers), got {n_rows}"),
                      tr("不要删行；缺失值交给 Pipeline 里的 SimpleImputer",
                         "don't drop rows; leave the missing values to the SimpleImputer in the Pipeline"))
    if n_nan == 0:
        return report(name, False, tr("交给 CV 的 X 里已经没有缺失值了——说明在 CV 之外先做了填充",
                                      "the X given to CV has no missing values left, which means it was imputed "
                                      "outside CV first"),
                      tr("把原始的 X（age 有 177 个缺失）直接交给 cross_val_score，填充只在 Pipeline 里做。",
                         "give the raw X (age has 177 missing values) directly to cross_val_score, and impute "
                         "only inside the Pipeline.") + leak_note)
    try:
        redo = cross_val_score(clone(pipe), X, yref, cv=_cv())
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"用你的 pipe 和 X 重算 CV 时出错 {type(e).__name__}: {e}",
                                      f"error while recomputing CV with your pipe and X: {type(e).__name__}: {e}"))
    if not np.allclose(scores, redo, atol=1e-6):
        return report(name, False, tr("这 5 个分数不是用你传入的 pipe 在这个 X 上、按指定的分层 5 折算出来的",
                                      "these 5 scores weren't computed by the pipe you passed, on this X, with the "
                                      "specified stratified 5 folds"),
                      tr("确认 cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)，"
                         "并且传给自查的 pipe、X 就是交给 cross_val_score 的那两个",
                         "make sure cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), and that the "
                         "pipe and X you pass to the self-check are the ones you gave to cross_val_score"))
    exp = _titanic_cv_scores().mean()
    return report(name, abs(scores.mean() - exp) < 0.02,
                  tr(f"平均准确率与参考实现相差超过 0.02（实际 {scores.mean():.3f}）",
                     f"the mean accuracy differs from the reference implementation by more than 0.02 "
                     f"(got {scores.mean():.3f})"),
                  tr("特征用 pclass / age / fare / sex（female=1）；模型用 LogisticRegression(max_iter=1000)",
                     "use the features pclass / age / fare / sex (female=1) and the model "
                     "LogisticRegression(max_iter=1000)"))


def _bv_pair_hint():
    return tr("误差要把每一份带噪声的 y 和每一个模型的预测两两配对；别假设数组的形状——"
              "模型个数是 y_predict.shape[1]、噪声份数是 y_test.shape[1]、测试点数是 len(f_test)，"
              "或者直接广播：y_test[:, :, None] - y_predict[:, None, :]",
              "the error has to pair every noisy y with every model's prediction; don't assume the array "
              "shapes: the number of models is y_predict.shape[1], the number of noise draws is "
              "y_test.shape[1], and the number of test points is len(f_test), "
              "or just broadcast: y_test[:, :, None] - y_predict[:, None, :]")


def bias_variance(fn):
    """Lecture S3: decompose(y_predict, y_test, f_test) -> (error, bias², variance, noise), each already
    averaged over the test points.

    The test data has the same shapes as in the lecture: 1000 test points × 50 models, and 1000 × 50 noisy y
    (random arrays, not the lecture's data). So a double loop written like the sklearn example passes whether
    its loop bounds use the lecture's globals N_REPEAT / N_TEST or the array shapes, and a vectorized
    broadcasting version passes too. It detects "diagonal pairing" (model j paired only with noisy y j), bias
    compared with the noisy y, and variance with ddof=1; when the function raises IndexError / ValueError
    (most likely a wrong shape assumption) it hints "pair them all, don't assume shapes"."""
    import math
    name = tr("偏差-方差分解", "Bias-variance decomposition")
    rng = np.random.default_rng(3)
    f_test = rng.normal(size=_BV_TEST)
    y_predict = f_test[:, None] + 0.3 + rng.normal(0, 0.5, (_BV_TEST, _BV_REPEAT))   # 50 models, with a little systematic bias
    y_test = f_test[:, None] + rng.normal(0, 0.2, (_BV_TEST, _BV_REPEAT))            # 50 noisy y per test point
    try:
        got = fn(y_predict.copy(), y_test.copy(), f_test.copy())
    except NotImplementedError:
        return report(name, False, tr("函数还没有实现（仍是 NotImplementedError）",
                                      "the function is not implemented yet (it still raises NotImplementedError)"))
    except (IndexError, ValueError) as e:
        return report(name, False, _runtime_error(e), _bv_pair_hint())
    except Exception as e:  # noqa: BLE001
        return report(name, False, _runtime_error(e),
                      tr("先读报错信息的最后一行，再用 print() 检查中间变量",
                         "read the last line of the error message first, then use print() to check the "
                         "intermediate variables"))
    try:
        got = np.array([float(v) for v in got])
    except (TypeError, ValueError):
        return report(name, False, tr("应返回 4 个数：(error, bias2, var, noise)",
                                      "should return 4 numbers: (error, bias2, var, noise)"))
    if got.shape != (4,):
        return report(name, False, tr(f"应返回 4 个数：(error, bias2, var, noise)，实际 {got.shape[0]} 个",
                                      f"should return 4 numbers: (error, bias2, var, noise), got {got.shape[0]}"))
    exp = np.array(_decompose(y_predict, y_test, f_test))
    labels = [tr("误差", "error"), tr("偏差²", "bias²"), tr("方差", "variance"), tr("噪声", "noise")]
    bad = [i for i in range(4) if not math.isclose(got[i], exp[i], rel_tol=1e-9, abs_tol=1e-12)]
    if not bad:
        return report(name, True)
    hints = [
        tr("误差：在每个测试点上，把每一份带噪声的 y 和每一个模型的预测两两配对求平方差，再全部平均"
           "（y_test[:, :, None] - y_predict[:, None, :]）",
           "error: at each test point, pair every noisy y with every model's prediction, take the squared "
           "differences, then average them all (y_test[:, :, None] - y_predict[:, None, :])"),
        tr("偏差²：先在每个测试点上对所有模型的预测取平均，再和真函数 f（不是带噪声的 y）比，平方后对测试点平均",
           "bias²: at each test point, first average the predictions of all models, then compare with the true "
           "function f (not the noisy y), square, and average over the test points"),
        tr("方差：每个测试点上各模型预测的方差（np.var，默认 ddof=0），再对测试点平均",
           "variance: the variance of the models' predictions at each test point (np.var, default ddof=0), "
           "averaged over the test points"),
        tr("噪声：每个测试点上那几份带噪声 y 的方差，再对测试点平均",
           "noise: the variance of the noisy y draws at each test point, averaged over the test points"),
    ]
    hint = hints[bad[0]]
    if bad[0] == 0 and math.isclose(got[0], np.mean((y_test - y_predict) ** 2), rel_tol=1e-9):
        hint = tr("误差用了对角配对：第 j 个模型只和第 j 份带噪声的 y 配对。要两两配对——每一份 y 和每一个模型都比一次，"
                  "共 模型数 × 噪声份数 个组合（y_test[:, :, None] - y_predict[:, None, :]，或照 sklearn 示例写两层循环）",
                  "the error uses diagonal pairing: model j is paired only with noisy y j. Pair them all: compare "
                  "every y with every model, number of models × number of noise draws combinations in total "
                  "(y_test[:, :, None] - y_predict[:, None, :], or two nested loops as in the sklearn example)")
    elif bad[0] == 1 and math.isclose(got[1], np.mean((y_test.mean(axis=1) - y_predict.mean(axis=1)) ** 2), rel_tol=1e-9):
        hint = tr("偏差²要和真函数 f_test 比；你比的是带噪声的 y 的平均",
                  "bias² should be compared with the true function f_test; you compared with the mean of the noisy y")
    elif 2 in bad and math.isclose(got[2], np.mean(y_predict.var(axis=1, ddof=1)), rel_tol=1e-9):
        hint = tr("方差用了 ddof=1；本节与 sklearn 示例一致，用 np.var 的默认值 ddof=0",
                  "the variance uses ddof=1; this section follows the sklearn example and uses np.var's default, ddof=0")
    return report(name, False, tr(f"{'、'.join(labels[i] for i in bad)} 与参考实现不一致",
                                  f"{', '.join(labels[i] for i in bad)} doesn't match the reference implementation"),
                  hint)


def ensemble_bias_variance(results):
    """Lecture S3: {"Tree": (e, b, v, n), "Bagging(Tree)": (...), "RandomForest": (...)}. The thresholds come
    from measurements over 10 data seeds."""
    name = tr("单棵树 vs Bagging vs 随机森林", "Single tree vs Bagging vs random forest")
    keys = ("Tree", "Bagging(Tree)", "RandomForest")
    try:
        tree, bag, rf = (np.asarray(results[k], dtype=float).ravel() for k in keys)
    except (KeyError, TypeError, ValueError, IndexError):
        return report(name, False, tr('应传入字典，键为 "Tree"、"Bagging(Tree)"、"RandomForest"，值为 decompose 返回的 4 个数',
                                      'pass in a dict with the keys "Tree", "Bagging(Tree)", and "RandomForest", '
                                      'whose values are the 4 numbers returned by decompose'))
    if any(r.shape != (4,) for r in (tree, bag, rf)):
        return report(name, False, tr("每个模型应有 4 个数：(误差, 偏差², 方差, 噪声)",
                                      "each model should have 4 numbers: (error, bias², variance, noise)"))
    for k, r in zip(keys, (tree, bag, rf)):
        if abs(r[0] - r[1:].sum()) > 1e-3:
            return report(name, False, tr(f"{k}：误差与 偏差²+方差+噪声 相差 {abs(r[0] - r[1:].sum()):.4f}，超过 0.001",
                                          f"{k}: the error differs from bias² + variance + noise by "
                                          f"{abs(r[0] - r[1:].sum()):.4f}, more than 0.001"),
                          tr("检查分解函数；四个量都要对测试点取平均",
                             "check the decomposition function; all four quantities must be averaged over the test points"))
        if not 0.008 <= r[3] <= 0.012:
            return report(name, False, tr(f"{k} 的噪声应约为 0.01（噪声标准差 0.1 的平方），实际 {r[3]:.4f}",
                                          f"the noise of {k} should be about 0.01 (the square of the noise "
                                          f"standard deviation 0.1), got {r[3]:.4f}"),
                          tr("用 make_datasets() 的默认设定（noise=0.1, seed=0）",
                             "use the default settings of make_datasets() (noise=0.1, seed=0)"))
    if not 0.010 <= tree[2] <= 0.020:
        return report(name, False, tr(f"单棵树的方差应在 0.010–0.020，实际 {tree[2]:.4f}",
                                      f"the variance of the single tree should be between 0.010 and 0.020, "
                                      f"got {tree[2]:.4f}"),
                      tr("DecisionTreeRegressor(random_state=0) 不限深度；50 份训练集各训一棵",
                         "DecisionTreeRegressor(random_state=0) with no depth limit; train one tree on each of "
                         "the 50 training sets"))
    if not bag[2] <= 0.8 * tree[2]:
        return report(name, False, tr(f"Bagging 的方差（{bag[2]:.4f}）应明显低于单棵树（{tree[2]:.4f}）",
                                      f"the variance of Bagging ({bag[2]:.4f}) should be clearly lower than that "
                                      f"of the single tree ({tree[2]:.4f})"),
                      tr("BaggingRegressor(DecisionTreeRegressor(), n_estimators=10, random_state=i)，"
                         "每份训练集都要新建一个模型",
                         "BaggingRegressor(DecisionTreeRegressor(), n_estimators=10, random_state=i); "
                         "create a new model for every training set"))
    if not rf[2] < bag[2]:
        return report(name, False, tr(f"100 棵树的随机森林方差（{rf[2]:.4f}）应低于 10 棵树的 Bagging（{bag[2]:.4f}）",
                                      f"the variance of the 100-tree random forest ({rf[2]:.4f}) should be lower "
                                      f"than that of 10-tree Bagging ({bag[2]:.4f})"),
                      "RandomForestRegressor(n_estimators=100, random_state=i)")
    return report(name, abs(bag[1] - tree[1]) < 0.002,
                  tr(f"Bagging 与单棵树的偏差²应几乎相同，实际相差 {abs(bag[1] - tree[1]):.4f}",
                     f"Bagging and the single tree should have almost the same bias², "
                     f"but they differ by {abs(bag[1] - tree[1]):.4f}"))


def calhousing_models(lr_scores, rf_scores, hgbt_scores):
    """Lecture S3: the 5-fold R² of LR / RF / HGBT on California Housing (with the same KFold)."""
    name = tr("California Housing 5 折 R²（只核对数值）", "California Housing 5-fold R² (values only)")
    try:
        lr, rf, hg = (np.ravel(np.asarray(s, dtype=float)) for s in (lr_scores, rf_scores, hgbt_scores))
    except (TypeError, ValueError):
        return report(name, False, tr("应传入三组 cross_val_score 的分数：ck.calhousing_models(lr, rf, hgbt)",
                                      "pass in three sets of cross_val_score scores: ck.calhousing_models(lr, rf, hgbt)"))
    cv_hint = tr("cv = KFold(n_splits=5, shuffle=True, random_state=42)，scoring=\"r2\"，三个模型用同一个 cv",
                 "cv = KFold(n_splits=5, shuffle=True, random_state=42), scoring=\"r2\", the same cv for all three models")
    if not all(s.shape == (5,) for s in (lr, rf, hg)):
        return report(name, False, tr("每组应是 5 个分数", "each set should have 5 scores"), cv_hint)
    for label, s, lo, hi in ((tr("线性回归", "linear regression"), lr, 0.57, 0.63),
                             (tr("随机森林", "random forest"), rf, 0.78, 0.84),
                             ("HistGradientBoosting", hg, 0.81, 0.87)):
        if not lo <= s.mean() <= hi:
            return report(name, False, tr(f"{label}的平均 R² 应在 [{lo}, {hi}]，实际 {s.mean():.4f}",
                                          f"the mean R² of {label} should be in [{lo}, {hi}], got {s.mean():.4f}"),
                          cv_hint)
    return report(name, (hg - rf).mean() > 0.01,
                  tr(f"HGBT 的平均 R² 应比随机森林高 0.01 以上，实际差 {(hg - rf).mean():+.4f}",
                     f"the mean R² of HGBT should beat the random forest by more than 0.01, "
                     f"but the difference is {(hg - rf).mean():+.4f}"),
                  tr("检查三组分数的顺序：(线性回归, 随机森林, HGBT)",
                     "check the order of the three sets of scores: (linear regression, random forest, HGBT)"))


def wrong_cv_error(err):
    return _in_range(tr("错误流程的 CV 误差", "CV error of the wrong procedure"), err, 0.0, 0.15,
                     tr("先在全部 50 个样本上选特征、再做 CV——误差应该低得离谱（这正是泄漏的味道）",
                        "select features on all 50 samples first, then run CV: the error should be absurdly low "
                        "(that's exactly what a leak smells like)"))


def right_cv_error(err):
    return _in_range(tr("正确流程的 CV 误差", "CV error of the right procedure"), err, 0.35, 0.65,
                     tr("特征选择放进每一折内部：每折只用训练折的样本选特征，误差应回到 50% 左右",
                        "put feature selection inside each fold: each fold selects features using only the "
                        "training-fold samples, and the error should come back to about 50%"))


def group_split_accs(acc_record, acc_group):
    """05_exercises E5: the 5-fold mean accuracy of splitting by well (StratifiedKFold) vs by mouse (GroupKFold)."""
    name = tr("按组划分（GroupKFold）", "Splitting by group (GroupKFold)")
    try:
        a, b = float(acc_record), float(acc_group)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入两个数：acc_record, acc_group", "pass in two numbers: acc_record, acc_group"))
    if not 0.80 <= a <= 1.0:
        return report(name, False, tr(f"按孔随机拆的准确率应高得可疑（≥ 0.80），实际 {a:.3f}",
                                      f"the accuracy of a random split by well should be suspiciously high "
                                      f"(≥ 0.80), got {a:.3f}"),
                      tr("按孔拆时同一只小鼠的孔会同时落进训练折和验证折；"
                         "用 StratifiedKFold(5, shuffle=True, random_state=0)——数据按小鼠顺序排列，不打乱的 cv=5 几乎等于按组拆",
                         "when you split by well, wells from the same mouse land in both the training and the "
                         "validation folds; use StratifiedKFold(5, shuffle=True, random_state=0). The data is "
                         "sorted by mouse, so an unshuffled cv=5 is almost the same as splitting by group"))
    if not 0.30 <= b <= 0.70:
        return report(name, False, tr(f"按小鼠拆的准确率应回到 0.5 附近（[0.30, 0.70]），实际 {b:.3f}",
                                      f"the accuracy of splitting by mouse should come back to about 0.5 "
                                      f"([0.30, 0.70]), got {b:.3f}"),
                      tr("用 GroupKFold(5, shuffle=True, random_state=0)，并把 groups=mouse_id 传给 cross_val_score",
                         "use GroupKFold(5, shuffle=True, random_state=0) and pass groups=mouse_id to cross_val_score"))
    return report(name, a - b >= 0.2, tr(f"两种拆法的差距应明显（≥ 0.2），实际 {a - b:.3f}",
                                         f"the gap between the two splits should be clear (≥ 0.2), got {a - b:.3f}"),
                  tr("检查两次是否用了同一个模型 KNeighborsClassifier(n_neighbors=5)",
                     "check that both runs use the same model, KNeighborsClassifier(n_neighbors=5)"))


# ---------- homework ----------
def titanic_lr_f1(mean):
    return _in_range(tr("逻辑回归 macro-F1（只核对数值）", "Logistic regression macro-F1 (values only)"), mean, 0.72, 0.82,
                     tr('cross_validate(lr_pipe, X, y, cv=cv, scoring="f1_macro")，取 test_score 的均值',
                        'cross_validate(lr_pipe, X, y, cv=cv, scoring="f1_macro"), then take the mean of test_score'))


def titanic_rf_f1(mean):
    return _in_range(tr("随机森林 macro-F1（只核对数值）", "Random forest macro-F1 (values only)"), mean, 0.76, 0.88,
                     tr("随机森林用同一套特征与同一个 cv；n_estimators=100, random_state=42",
                        "the random forest uses the same features and the same cv; n_estimators=100, random_state=42"))


def titanic_hgbt_f1(mean):
    """Homework A2: macro-F1 of HistGradientBoostingClassifier. Whether it beats the random forest is for you
    to judge from the per-fold differences; it isn't checked here."""
    return _in_range(tr("梯度提升树 macro-F1（只核对数值）", "Gradient-boosted trees macro-F1 (values only)"),
                     mean, 0.76, 0.88,
                     tr('HistGradientBoostingClassifier(random_state=42) 直接用含缺失值的 X；'
                        '与 A 用同一个 cv，cross_validate(..., scoring="f1_macro")',
                        'HistGradientBoostingClassifier(random_state=42) uses the X with missing values directly; '
                        'use the same cv as in A, cross_validate(..., scoring="f1_macro")'))


def leak_outside_acc(acc):
    return _in_range(tr("CV 外选特征的准确率", "Accuracy with feature selection outside CV"), acc, 0.65, 1.0,
                     tr("SelectKBest 先在全部数据上 fit，再把选出的特征交给 cross_val_score——结果应明显虚高",
                        "fit SelectKBest on all the data first, then give the selected features to "
                        "cross_val_score: the result should be clearly inflated"))


def leak_inside_acc(acc):
    return _in_range(tr("CV 内选特征的准确率", "Accuracy with feature selection inside CV"), acc, 0.35, 0.65,
                     tr("把 SelectKBest 放进 Pipeline，再把整个 Pipeline 交给 cross_val_score——随机数据上应接近 0.5",
                        "put SelectKBest in the Pipeline, then give the whole Pipeline to cross_val_score: on "
                        "random data it should be close to 0.5"))
