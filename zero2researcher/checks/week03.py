"""Week 3 self-checks. Usage: from zero2researcher.checks import week03 as ck; ck.survival_by_sex(result)

For numeric exercises, pass in the result you computed (a dict or a Series from groupby both work);
for function/class exercises, pass in the function or class itself (no parentheses), e.g. ck.bank_account(BankAccount).
For questions where you have to count or find something yourself (e.g. the number of first-class women), the
expected value is computed inside the check function, and a failure only explains the method, without printing the answer.
"""
import numpy as np

from . import report, close, safe_call
from .. import data, tr


# ---------- reference implementation ----------
def _titanic():
    return data.load_titanic()


def _penguins():
    return data.load_penguins()


def _as_dict(obj):
    """Turn a dict / pandas Series into a plain dict; return None if that isn't possible."""
    if isinstance(obj, dict):
        return obj
    try:
        return dict(obj.items())
    except AttributeError:
        return None


def _need_dict():
    return tr("应传入 dict 或 groupby 得到的 Series", "pass in a dict or a Series from groupby")


def _not_implemented():
    return tr("还有方法没有实现（仍是 NotImplementedError）",
              "some methods are not implemented yet (they still raise NotImplementedError)")


def _runtime_error(e):
    return tr(f"运行时出错 {type(e).__name__}: {e}", f"error while running: {type(e).__name__}: {e}")


def _read_error_hint():
    return tr("先读报错信息的最后一行，再用 print() 检查中间变量",
              "read the last line of the error message first, then use print() to check the intermediate variables")


def _compare_dict(name, got, exp, hint, tol=1e-3):
    if got is None:
        return report(name, False, _need_dict(), hint)
    if set(got) != set(exp):
        return report(name, False, tr(f"键应为 {sorted(exp)}，实际 {sorted(got)}",
                                      f"the keys should be {sorted(exp)}, got {sorted(got)}"), hint)
    bad = [k for k in exp if not close(got[k], exp[k], tol=tol)]
    if bad:
        return report(name, False, tr(f"{bad[0]!r} 的数值不对（期望约 {exp[bad[0]]:.3f}）",
                                      f"wrong value for {bad[0]!r} (expected about {exp[bad[0]]:.3f})"), hint)
    return report(name, True)


# ---------- lecture/homework: Pandas ----------
def survival_by_sex(obj):
    exp = _titanic().groupby("sex")["survived"].mean().to_dict()
    return _compare_dict(tr("按性别的生还率", "Survival rate by sex"), _as_dict(obj), exp,
                         tr('titanic.groupby("sex")["survived"].mean()；survived 列取均值就是生还率',
                            'titanic.groupby("sex")["survived"].mean(); the mean of the survived column is the survival rate'))


def survival_by_class(obj):
    exp = {int(k): v for k, v in _titanic().groupby("pclass")["survived"].mean().items()}
    got = _as_dict(obj)
    if got is not None:
        try:
            got = {int(k): v for k, v in got.items()}
        except (TypeError, ValueError):
            got = None
    return _compare_dict(tr("按舱位的生还率", "Survival rate by class"), got, exp,
                         'titanic.groupby("pclass")["survived"].mean()')


def survival_by_sex_class(obj):
    exp = {(str(k[0]), int(k[1])): v
           for k, v in _titanic().groupby(["sex", "pclass"])["survived"].mean().items()}
    got = _as_dict(obj)
    if got is not None:
        try:
            got = {(str(k[0]), int(k[1])): v for k, v in got.items()}
        except (TypeError, ValueError, IndexError):
            got = None
    return _compare_dict(tr("按性别×舱位的生还率", "Survival rate by sex × class"), got, exp,
                         tr('titanic.groupby(["sex", "pclass"])["survived"].mean()，键是 (性别, 舱位) 元组',
                            'titanic.groupby(["sex", "pclass"])["survived"].mean(); the keys are (sex, class) tuples'))


def first_class_female(n):
    name = tr("头等舱女性人数", "Number of first-class women")
    t = _titanic()
    exp = len(t.loc[(t["sex"] == "female") & (t["pclass"] == 1)])
    try:
        got = int(n)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个整数，实际是 {type(n).__name__}",
                                      f"pass in an integer, got {type(n).__name__}"))
    return report(name, got == exp, tr(f"实际 {got}，与参考答案不符", f"got {got}, which doesn't match the reference answer"),
                  tr("两个条件各自加括号，用 & 连接，再用 len() 数行数",
                     "put each condition in its own parentheses, join them with &, then count the rows with len()"))


def most_expensive_town(town):
    name = tr("平均票价最高的港口", "Port with the highest mean fare")
    exp = _titanic().groupby("embark_town")["fare"].mean().idxmax()
    return report(name, town == exp, tr(f"实际 {town!r}，与参考答案不符",
                                        f"got {town!r}, which doesn't match the reference answer"),
                  tr('groupby("embark_town")["fare"].mean() 之后用 .idxmax() 拿到最大值对应的组名（不是最大值本身）',
                     'after groupby("embark_town")["fare"].mean(), use .idxmax() to get the name of the group '
                     'with the largest value (not the largest value itself)'))


def best_who_group(group):
    name = tr("生还率最高的组", "Group with the highest survival rate")
    exp = _titanic().groupby("who")["survived"].mean().idxmax()
    return report(name, group == exp, tr(f"实际 {group!r}，与参考答案不符",
                                         f"got {group!r}, which doesn't match the reference answer"),
                  tr('groupby("who")["survived"].mean() 之后用 .idxmax()',
                     'after groupby("who")["survived"].mean(), use .idxmax()'))


def age_filled(s):
    name = tr("填充后的年龄列", "Filled age column")
    t = _titanic()
    exp = t["age"].fillna(t["age"].median()).to_numpy()
    try:
        arr = np.asarray(s, dtype=float)
    except (TypeError, ValueError):
        return report(name, False, tr("应传入填充后的 age 列（Series 或数组）",
                                      "pass in the filled age column (a Series or an array)"))
    if arr.shape != (891,):
        return report(name, False, tr(f"长度应为 891，实际 {arr.shape}", f"the length should be 891, got {arr.shape}"),
                      tr("填充一列，不要丢掉任何行", "fill the column; don't drop any rows"))
    if np.isnan(arr).any():
        return report(name, False, tr(f"仍有 {int(np.isnan(arr).sum())} 个缺失值",
                                      f"{int(np.isnan(arr).sum())} missing values remain"),
                      'titanic["age"].fillna(titanic["age"].median())')
    return report(name, bool(np.allclose(arr, exp)), tr("数值不对", "the values are wrong"),
                  tr("用中位数（28.0）填充：fillna(titanic[\"age\"].median())",
                     "fill with the median (28.0): fillna(titanic[\"age\"].median())"))


# ---------- lecture/exercises: classes ----------
def bank_account(cls):
    name = "BankAccount"
    ok, acct = safe_call(name, cls, "Ada", 100)
    if not ok:
        return False
    try:
        acct.deposit(50)
        if not close(acct.balance, 150):
            return report(name, False, tr(f"存入 50 后余额应为 150，实际 {acct.balance}",
                                          f"after depositing 50 the balance should be 150, got {acct.balance}"),
                          tr("deposit 里 self.balance += amount", "in deposit: self.balance += amount"))
        acct.withdraw(30)
        if not close(acct.balance, 120):
            return report(name, False, tr(f"取出 30 后余额应为 120，实际 {acct.balance}",
                                          f"after withdrawing 30 the balance should be 120, got {acct.balance}"),
                          tr("withdraw 里 self.balance -= amount", "in withdraw: self.balance -= amount"))
        acct.withdraw(10_000)
        if not close(acct.balance, 120):
            return report(name, False, tr("余额不足时不应扣款", "nothing should be withdrawn when the balance is too low"),
                          tr("withdraw 里先比较 amount 和 self.balance",
                             "in withdraw, compare amount with self.balance first"))
        if not close(acct.get_balance(), 120):
            return report(name, False, tr("get_balance() 应返回当前余额", "get_balance() should return the current balance"))
        other = cls("Bob")
        if not close(other.balance, 0):
            return report(name, False, tr("不传初始余额时应默认为 0",
                                          "without an initial balance, the balance should default to 0"),
                          "def __init__(self, owner, balance=0)")
        if not close(acct.balance, 120):
            return report(name, False, tr("两个对象的余额互相干扰了", "the balances of the two objects interfere with each other"),
                          tr("余额要存在 self.balance 上，而不是全局变量",
                             "store the balance on self.balance, not in a global variable"))
    except NotImplementedError:
        return report(name, False, _not_implemented())
    except Exception as e:  # noqa: BLE001
        return report(name, False, _runtime_error(e), _read_error_hint())
    return report(name, True)


# ---------- homework: TabularDataset ----------
def tabular_dataset(cls):
    name = "TabularDataset"
    X = np.arange(12).reshape(6, 2)
    y = np.array([0, 10, 20, 30, 40, 50])
    ok, ds = safe_call(name, cls, X, y)
    if not ok:
        return False
    try:
        n = len(ds)
        if n != 6:
            return report(name, False, tr(f"len(ds) 应为 6，实际 {n}", f"len(ds) should be 6, got {n}"),
                          tr("__len__ 返回样本个数 len(self.X)", "__len__ returns the number of samples, len(self.X)"))
        item = ds[2]
        if not (isinstance(item, tuple) and len(item) == 2):
            return report(name, False, tr("ds[i] 应返回 (x_i, y_i) 元组", "ds[i] should return an (x_i, y_i) tuple"),
                          tr("__getitem__ 里 return self.X[i], self.y[i]", "in __getitem__: return self.X[i], self.y[i]"))
        xi, yi = item
        if not (np.allclose(np.asarray(xi), X[2]) and close(yi, y[2])):
            return report(name, False, tr(f"ds[2] 应为 ({X[2]}, {y[2]})，实际 ({xi}, {yi})",
                                          f"ds[2] should be ({X[2]}, {y[2]}), got ({xi}, {yi})"))
    except NotImplementedError:
        return report(name, False, _not_implemented())
    except Exception as e:  # noqa: BLE001
        return report(name, False, _runtime_error(e), _read_error_hint())
    return report(name, True)


# ---------- lecture: your first classifier ----------
def iris_accuracy(acc):
    name = tr("Iris 准确率", "Iris accuracy")
    try:
        acc = float(acc)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(acc).__name__}",
                                      f"pass in a number, got {type(acc).__name__}"))
    return report(name, 0.9 < acc <= 1.0, tr(f"应大于 0.9，实际 {acc:.4f}", f"should be above 0.9, got {acc:.4f}"),
                  tr("model.fit(X, y) 之后用 model.score(X, y) 打分",
                     "after model.fit(X, y), score it with model.score(X, y)"))


def titanic_accuracy(acc):
    name = tr("Titanic 准确率", "Titanic accuracy")
    try:
        acc = float(acc)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(acc).__name__}",
                                      f"pass in a number, got {type(acc).__name__}"))
    return report(name, 0.75 <= acc <= 0.85, tr(f"应在 0.75–0.85 之间，实际 {acc:.4f}",
                                                 f"should be between 0.75 and 0.85, got {acc:.4f}"),
                  tr("四个特征：sex（female=1）、pclass、age（中位数填充）、fare；"
                     "train_test_split(..., test_size=0.25, random_state=42, stratify=target)",
                     "four features: sex (female=1), pclass, age (filled with the median), and fare; "
                     "train_test_split(..., test_size=0.25, random_state=42, stratify=target)"))


# ---------- checkpoint: Palmer Penguins ----------
def penguins_shape(df):
    name = tr("企鹅数据读取", "Loading the penguin data")
    try:
        shape = tuple(df.shape)
    except AttributeError:
        return report(name, False, tr("应传入 DataFrame", "pass in a DataFrame"), "penguins = data.load_penguins()")
    return report(name, shape == (344, 7), tr(f"shape 应为 (344, 7)，实际 {shape}", f"shape should be (344, 7), got {shape}"),
                  tr("data.load_penguins()，不要提前删行", "data.load_penguins(); don't drop any rows yet"))


def penguins_missing(n):
    name = tr("含缺失值的行数", "Rows with missing values")
    exp = int(_penguins().isna().any(axis=1).sum())
    try:
        n = int(n)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个整数，实际是 {type(n).__name__}",
                                      f"pass in an integer, got {type(n).__name__}"))
    return report(name, n == exp, tr(f"实际 {n}，与参考答案不符", f"got {n}, which doesn't match the reference answer"),
                  tr("先按行问“这一行有没有缺失”（isna().any(axis=1)），再求和；不要把各列的缺失数直接相加",
                     "first ask, row by row, \"does this row have a missing value?\" (isna().any(axis=1)), then sum; "
                     "don't just add up the missing counts of the columns"))


def penguins_clean(df):
    name = tr("清洗后的企鹅数据", "Cleaned penguin data")
    exp_rows = len(_penguins().dropna())
    try:
        n_na = int(df.isna().sum().sum())
        shape = tuple(df.shape)
    except AttributeError:
        return report(name, False, tr("应传入 DataFrame", "pass in a DataFrame"))
    if n_na:
        return report(name, False, tr(f"仍有 {n_na} 个缺失值", f"{n_na} missing values remain"),
                      tr("dropna() 整行删除", "dropna() removes whole rows"))
    return report(name, shape == (exp_rows, 7), tr(f"shape 应为 ({exp_rows}, 7)，实际 {shape}",
                                                   f"shape should be ({exp_rows}, 7), got {shape}"),
                  tr("penguins.dropna() 即可：删含缺失的行，不要删列",
                     "penguins.dropna() is all you need: drop the rows with missing values, not the columns"))


def mass_by_species(obj):
    name = tr("各物种平均体重", "Mean body mass per species")
    got = _as_dict(obj)
    p = _penguins()
    refs = [p.dropna().groupby("species")["body_mass_g"].mean().to_dict(),
            p.groupby("species")["body_mass_g"].mean().to_dict()]
    hint = 'clean.groupby("species")["body_mass_g"].mean()'
    if got is None:
        return report(name, False, _need_dict(), hint)
    for exp in refs:
        if set(got) == set(exp) and all(close(got[k], exp[k], tol=1e-3) for k in exp):
            return report(name, True)
    rounded = {k: round(v, 1) for k, v in refs[0].items()}
    return report(name, False, tr(f"期望约 {rounded}", f"expected about {rounded}"), hint)
