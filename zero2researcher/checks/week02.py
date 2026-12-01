"""Week 2 self-checks. Usage: from zero2researcher.checks import week02 as ck; ck.is_palindrome(is_palindrome)

For the function exercises, pass in the function you wrote itself (no parentheses), e.g. ck.word_counts(word_counts).
"""
import csv
import os

import numpy as np

from . import report, close, safe_call
from .. import data, tr


# ---------- reference implementation ----------
def _clean(word):
    return "".join(c for c in word.lower() if c.isalpha())


def _counts(path):
    counts = {}
    with open(path) as f:
        for token in f.read().split():
            w = _clean(token)
            if w:
                counts[w] = counts.get(w, 0) + 1
    return counts


def _top(counts, k):
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def _scores():
    return np.array(data.load_scores(), dtype=float)


def _invalid_mask():
    s = _scores()
    return (s < 0) | (s > 100)


def _clean_scores():
    s = _scores()
    s[_invalid_mask()] = np.nan
    return s


def _digits():
    from sklearn.datasets import load_digits
    d = load_digits()
    return d.images, d.target


# ---------- lecture: functions ----------
def celsius_to_fahrenheit(fn):
    for c, f in [(0, 32), (100, 212), (-40, -40), (37, 98.6)]:
        ok, got = safe_call("celsius_to_fahrenheit", fn, c)
        if not ok:
            return False
        if not close(got, f):
            return report("celsius_to_fahrenheit", False, tr(f"输入 {c} 期望 {f}，实际 {got}", f"input {c}: expected {f}, got {got}"), "F = C × 9 / 5 + 32")
    return report("celsius_to_fahrenheit", True)


def is_palindrome(fn):
    cases = {"Racecar": True, "A man, a plan, a canal: Panama": True, "python": False, "": True}
    for s, exp in cases.items():
        ok, got = safe_call("is_palindrome", fn, s)
        if not ok:
            return False
        if got != exp:
            return report("is_palindrome", False, tr(f"is_palindrome({s!r}) 期望 {exp}，实际 {got}", f"is_palindrome({s!r}): expected {exp}, got {got}"),
                          tr("先转小写并去掉所有非字母字符，再与反转后的自己比较",
                             "convert to lowercase and remove every non-letter character, then compare with its own reverse"))
    return report("is_palindrome", True)


def clean_word(fn):
    cases = {"Hello,": "hello", "don't": "dont", "ROMEO:": "romeo", "123": ""}
    for s, exp in cases.items():
        ok, got = safe_call("clean_word", fn, s)
        if not ok:
            return False
        if got != exp:
            return report("clean_word", False, tr(f"clean_word({s!r}) 期望 {exp!r}，实际 {got!r}", f"clean_word({s!r}): expected {exp!r}, got {got!r}"),
                          tr("转小写，只保留字母（str.isalpha()）", "convert to lowercase and keep only letters (str.isalpha())"))
    return report("clean_word", True)


# ---------- lecture/homework: files ----------
def word_counts(fn):
    p = data.path("tinyshakespeare.txt")
    ok, got = safe_call("word_counts", fn, p)
    if not ok:
        return False
    exp = _counts(p)
    if not isinstance(got, dict):
        return report("word_counts", False, tr(f"应返回 dict，实际是 {type(got).__name__}", f"should return a dict, got {type(got).__name__}"))
    if len(got) != len(exp):
        return report("word_counts", False, tr(f"应有 {len(exp)} 个不同的词，实际 {len(got)} 个", f"should have {len(exp)} distinct words, got {len(got)}"),
                      tr("用 .split() 按空白切词，每个词用 clean_word 清洗，清洗后为空的跳过",
                         "split on whitespace with .split(), clean each word with clean_word, and skip words that are empty after cleaning"))
    bad = [w for w in ("the", "romeo", "king") if got.get(w) != exp[w]]
    return report("word_counts", not bad, tr(f"{bad[0] if bad else ''!r} 的次数不对", f"wrong count for {bad[0] if bad else ''!r}"))


def top_k(fn):
    counts = _counts(data.path("tinyshakespeare.txt"))
    ok, got = safe_call("top_k", fn, counts, 20)
    if not ok:
        return False
    exp = _top(counts, 20)
    got = [tuple(x) for x in got] if isinstance(got, list) else got
    return report("top_k", got == exp, tr(f"前3个应为 {exp[:3]}，实际 {got[:3] if isinstance(got, list) else got}",
                     f"the first 3 should be {exp[:3]}, got {got[:3] if isinstance(got, list) else got}"),
                  tr("返回 (词, 次数) 元组的列表，按次数从大到小；次数相同时按字母顺序",
                     "return a list of (word, count) tuples, sorted by count from high to low; break ties alphabetically"))


def top_words_csv(path):
    if not os.path.exists(path):
        return report(tr("高频词 CSV", "Top-words CSV"), False, tr(f"找不到文件 {path}", f"file not found: {path}"))
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    exp = _top(_counts(data.path("tinyshakespeare.txt")), 50)
    ok = (len(rows) == 50 and rows and set(rows[0]) >= {"word", "count"}
          and [(r["word"], int(r["count"])) for r in rows] == exp)
    return report(tr("高频词 CSV", "Top-words CSV"), ok,
                  tr("应有表头 word,count 和 50 行，按次数从大到小",
                     "should have the header word,count and 50 rows, sorted by count from high to low"))


# ---------- lecture: NumPy ----------
def scores_array(arr):
    arr = np.asarray(arr)
    return report(tr("成绩数组", "Scores array"), arr.shape == (30, 3) and np.allclose(arr, _scores()),
                  tr(f"shape 应为 (30, 3)，实际 {arr.shape}", f"shape should be (30, 3), got {arr.shape}"), "np.array(data.load_scores())")


def invalid_mask(mask):
    mask = np.asarray(mask)
    return report(tr("录入错误掩码", "Data-entry error mask"),
                  mask.shape == (30, 3) and mask.dtype == bool and (mask == _invalid_mask()).all(),
                  tr("应为 (30, 3) 的布尔数组，错误成绩处为 True",
                     "should be a (30, 3) boolean array that is True at the erroneous scores"), "(scores < 0) | (scores > 100)")


def subject_means(means):
    exp = np.nanmean(_clean_scores(), axis=0)
    means = np.asarray(means, dtype=float)
    return report(tr("各科平均分", "Mean score per subject"), means.shape == (3,) and np.allclose(means, exp),
                  tr(f"期望 {np.round(exp, 2)}，实际 {np.round(means, 2)}",
                     f"expected {np.round(exp, 2)}, got {np.round(means, 2)}"),
                  tr("先把错误成绩设为 np.nan，再用 np.nanmean(..., axis=0)",
                     "first set the erroneous scores to np.nan, then use np.nanmean(..., axis=0)"))


def zscores(z):
    s = _clean_scores()
    exp = (s - np.nanmean(s, axis=0)) / np.nanstd(s, axis=0)
    z = np.asarray(z, dtype=float)
    ok = z.shape == (30, 3) and np.allclose(z, exp, equal_nan=True)
    return report(tr("按科目的 z-score", "Per-subject z-scores"), ok, tr("数值不一致", "the values don't match"),
                  tr("每一列用自己的均值和标准差：(s - nanmean(axis=0)) / nanstd(axis=0)，利用广播",
                     "each column uses its own mean and standard deviation: (s - nanmean(axis=0)) / nanstd(axis=0), using broadcasting"))


def digits_shape(images):
    return report(tr("digits 图像数组", "digits image array"), np.asarray(images).shape == (1797, 8, 8),
                  tr(f"shape 应为 (1797, 8, 8)", f"shape should be (1797, 8, 8)"))


# ---------- homework ----------
def mean_images(arr):
    images, target = _digits()
    exp = np.stack([images[target == k].mean(axis=0) for k in range(10)])
    arr = np.asarray(arr)
    if arr.shape != (10, 8, 8):
        return report(tr("平均图像", "Mean images"), False, tr(f"shape 应为 (10, 8, 8)，实际 {arr.shape}",
                                                         f"shape should be (10, 8, 8), got {arr.shape}"))
    return report(tr("平均图像", "Mean images"), np.allclose(arr, exp), tr("数值不一致", "the values don't match"),
                  tr("用布尔掩码 images[target == k] 选出数字 k 的所有图片",
                     "use the boolean mask images[target == k] to select all images of digit k"))


def flattened(X):
    images, _ = _digits()
    X = np.asarray(X)
    return report(tr("展平", "Flattening"), X.shape == (1797, 64) and np.allclose(X, images.reshape(1797, 64)),
                  tr(f"shape 应为 (1797, 64)，实际 {X.shape}", f"shape should be (1797, 64), got {X.shape}"),
                  tr("images.reshape(1797, 64) 或 reshape(len(images), -1)", "images.reshape(1797, 64) or reshape(len(images), -1)"))


def normalized(X):
    images, _ = _digits()
    X = np.asarray(X)
    exp = images.reshape(1797, 64) / 16.0
    return report(tr("像素归一化", "Pixel normalization"), X.shape == exp.shape and np.allclose(X, exp),
                  tr("数值不一致", "the values don't match"),
                  tr("digits 的像素取值范围是 0–16，除以 16 得到 0–1", "digits pixels range from 0 to 16; divide by 16 to get 0–1"))


def best_student(name):
    avg = np.nanmean(_clean_scores(), axis=1)
    exp = data.load_names()[int(np.argmax(avg))]
    return report(tr("平均分最高的学生", "Student with the highest mean"), name == exp,
                  tr(f"期望 {exp}，实际 {name}", f"expected {exp}, got {name}"),
                  tr("对每一行（axis=1）求 nanmean，再用 np.argmax 找位置",
                     "take the nanmean of each row (axis=1), then find the position with np.argmax"))


def hamming(fn):
    cases = [("karolin", "kathrin", 3), ("1011101", "1001001", 2), ("abc", "abc", 0)]
    for a, b, exp in cases:
        ok, got = safe_call("hamming", fn, a, b)
        if not ok:
            return False
        if got != exp:
            return report("hamming", False, tr(f"hamming({a!r}, {b!r}) 期望 {exp}，实际 {got}", f"hamming({a!r}, {b!r}): expected {exp}, got {got}"),
                          tr("逐位比较两个等长字符串，统计不同的位置数",
                             "compare the two equal-length strings position by position and count the positions that differ"))
    return report("hamming", True)
