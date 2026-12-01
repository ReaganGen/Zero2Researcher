"""Week 20 check functions. Usage: from zero2researcher.checks import week20 as ck; ck.final_checklist(deliverables)

final_checklist only checks whether the deliverables checklist is complete and has no obvious problems
(page count, number of seeds, whether it runs end to end). It doesn't judge research quality; for that,
review it yourself with the peer-review form (or swap reviews with a study partner).
"""
import numbers
import re

from . import report
from .. import tr


def _fields():
    return {
        "title": tr("报告题目", "report title"),
        "report_file": tr("4 页报告（PDF）的文件名或链接", "file name or link of the 4-page report (PDF)"),
        "report_pages": tr("正文页数（不含参考文献与附录），1–4 的整数",
                           "number of main-text pages (excluding references and appendices), an integer 1-4"),
        "notebook_link": tr("可一键复现的 notebook 链接或仓库路径",
                            "link or repo path of the notebook that reproduces everything in one run"),
        "restart_and_run_all": tr("是否在全新运行时里'重启并运行全部'跑通过（True/False）",
                                  "whether 'restart and run all' in a fresh runtime has run through (True/False)"),
        "runtime_minutes": tr("一键运行的总耗时（分钟）", "total time of the one-click run (minutes)"),
        "hardware": tr("运行环境，如 'Colab T4 GPU' 或 'Colab CPU'",
                       "runtime environment, e.g. 'Colab T4 GPU' or 'Colab CPU'"),
        "seeds": tr("主实验用的随机种子列表（至少 3 个）", "list of random seeds for the main experiment (at least 3)"),
        "lab_notebook_link": tr("实验记录本链接", "link to the lab notebook"),
        "lab_entries": tr("实验记录条数", "number of lab-notebook entries"),
        "slides_file": tr("可选：讲解幻灯片或录屏的文件名或链接；没做讲解就填空字符串 \"\"",
                          "optional: file name or link of the talk slides or recording; if you didn't give a "
                          "talk, use the empty string \"\""),
        "baseline": tr("基线是什么（一句话）", "what the baseline is (one sentence)"),
        "ablations": tr("做了哪些消融（列表，每项一句话）", "which ablations you ran (a list, one sentence each)"),
        "ai_use_statement": tr("报告里是否有 AI 助手使用声明（True/False）",
                               "whether the report has an AI-assistant use statement (True/False)"),
        "limitations": tr("最重要的一条局限（一句话）", "the most important limitation (one sentence)"),
    }


def __getattr__(name):
    """FIELDS is read when used, so its descriptions follow set_language() (PEP 562)."""
    if name == "FIELDS":
        return _fields()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


MIN_LAB_ENTRIES = 5


def _placeholders():
    return tr(("在这里写", "待填"), ("write here",)) + ("todo", "tbd", "xxx")


def _blank(s):
    return not isinstance(s, str) or not s.strip() or s.strip().lower() in _placeholders()


def _is_int(x):
    """An integer (including NumPy integers, such as seeds made with np.arange), but not True/False."""
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def final_checklist(d):
    """Check that the final deliverables checklist dict (fields in FIELDS) is complete and acceptable."""
    name = tr("Capstone 终期交付物清单", "Capstone final deliverables checklist")
    fields = _fields()
    if not isinstance(d, dict):
        return report(name, False, tr(f"应传入一个 dict，实际是 {type(d).__name__}",
                                      f"pass a dict, got {type(d).__name__}"))
    missing = [k for k in fields if k not in d]
    if missing:
        return report(name, False, tr(f"缺少字段 {missing}", f"missing fields {missing}"),
                      tr("；".join(f"{k}：{fields[k]}" for k in missing), "; ".join(f"{k}: {fields[k]}" for k in missing)))
    for k in ("title", "report_file", "notebook_link", "hardware", "lab_notebook_link",
              "baseline", "limitations"):
        if _blank(d[k]):
            return report(name, False, tr(f"{k} 还没有填写", f"{k} isn't filled in yet"), fields[k])
    if not isinstance(d["slides_file"], str):
        return report(name, False, tr(f"slides_file 应是字符串，实际 {d['slides_file']!r}",
                                      f"slides_file should be a string, got {d['slides_file']!r}"), fields["slides_file"])
    pages = d["report_pages"]
    if not _is_int(pages) or not 1 <= pages <= 4:
        return report(name, False, tr(f"report_pages 应是 1–4 的整数，实际 {pages!r}",
                                      f"report_pages should be an integer 1-4, got {pages!r}"),
                      tr("正文限 4 页（参考文献、附录与 AI 使用声明不计）；超出的内容移到附录",
                         "the main text is limited to 4 pages (references, appendices, and the AI use statement "
                         "don't count); move anything beyond that to an appendix"))
    if d["restart_and_run_all"] is not True:
        return report(name, False, tr("restart_and_run_all 不是 True：notebook 还没有在全新运行时里一键跑通",
                                      "restart_and_run_all isn't True: the notebook hasn't yet run end to end in "
                                      "a fresh runtime"),
                      tr("Colab：'运行时 → 断开连接并删除运行时'，再'运行全部'；报告里的每个数字都应能在输出里找到",
                         "Colab: 'Runtime -> Disconnect and delete runtime', then 'Run all'; every number in the "
                         "report should appear in the output"))
    rt = d["runtime_minutes"]
    if isinstance(rt, bool) or not isinstance(rt, (int, float)) or not rt > 0:
        return report(name, False, tr(f"runtime_minutes 应是正数，实际 {rt!r}",
                                      f"runtime_minutes should be a positive number, got {rt!r}"),
                      tr("记录一键运行的实际耗时，写进报告的 Reproducibility 一节",
                         "record how long the one-click run actually takes, and put it in the report's "
                         "Reproducibility section"))
    seeds = d["seeds"]
    if (not isinstance(seeds, (list, tuple)) or not all(_is_int(s) for s in seeds)
            or len({int(s) for s in seeds}) < 3):
        return report(name, False, tr(f"seeds 应是至少 3 个不同整数的列表，实际 {seeds!r}",
                                      f"seeds should be a list of at least 3 different integers, got {seeds!r}"),
                      tr("课程的最小实验单元：≥3 个种子，报告均值 ± 标准差",
                         "the course's minimal experimental unit: >= 3 seeds, reporting mean ± standard deviation"))
    n = d["lab_entries"]
    if not _is_int(n) or n < MIN_LAB_ENTRIES:
        return report(name, False, tr(f"lab_entries 应是 ≥ {MIN_LAB_ENTRIES} 的整数，实际 {n!r}",
                                      f"lab_entries should be an integer >= {MIN_LAB_ENTRIES}, got {n!r}"),
                      tr("从第 8 周选题起，基线、主结果、每个消融都应各有一条实验记录",
                         "from the week 8 topic choice on, the baseline, the main results, and every ablation "
                         "should each have a lab-notebook entry"))
    abl = d["ablations"]
    if not isinstance(abl, (list, tuple)) or not abl or any(_blank(a) for a in abl):
        return report(name, False, tr("ablations 应是非空列表，每项一句话描述一个消融",
                                      "ablations should be a non-empty list, one sentence per ablation"),
                      tr("例如 'remove data augmentation (3 seeds)'；一次只拿掉一个组件",
                         "e.g. 'remove data augmentation (3 seeds)'; remove one component at a time"))
    if d["ai_use_statement"] is not True:
        return report(name, False, tr("报告里还没有 AI 助手使用声明", "the report has no AI-assistant use statement yet"),
                      tr("写明用了哪些工具、用在哪些部分、你如何核查它们的输出（模板第 7 节）",
                         "say which tools you used, for which parts, and how you checked their output "
                         "(section 7 of the template)"))
    return report(name, True)


def _count_words(text):
    # CJK characters count one each (CJK Extension A and the Unified Ideographs block); English counts words
    return len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", text)) + len(re.findall(r"[A-Za-z]+(?:'[a-z]+)?", text))


def reflection(text, min_words=300):
    """Personal reflection: not empty, not the untouched template, at least min_words long (Chinese
    counted by character, English by word)."""
    name = tr("个人反思", "personal reflection")
    if not isinstance(text, str) or not text.strip():
        return report(name, False, tr("反思还是空的", "the reflection is still empty"),
                      tr("按模板的问题写，至少 300 字", "answer the template's questions, at least 300 words"))
    if any(p in text for p in tr(("（在这里写）", "(在这里写)"), ("(Write here)", "(write here)"))):
        return report(name, False, tr("还留着模板里的 '（在这里写）'", "the template's '(Write here)' is still there"),
                      tr("把占位符换成你自己的文字", "replace the placeholder with your own text"))
    n = _count_words(text)
    return report(name, n >= min_words, tr(f"目前约 {n} 字（词），至少需要 {min_words}",
                                           f"about {n} words so far, at least {min_words} needed"),
                  tr("具体一点：写一个你卡住过的地方、一个改变了你想法的实验结果、下一步打算学什么",
                     "be specific: a place where you got stuck, an experimental result that changed your mind, "
                     "what you plan to learn next"))
