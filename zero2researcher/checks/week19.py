"""Week 19 check functions. Usage: from zero2researcher.checks import week19 as ck; ck.tool_schema(calculator_tool)

Function exercises pass in the function itself (no parentheses), e.g. ck.react_loop(run_agent).
Every check that needs a model creates its own agents.MockLLM internally (offline, free, deterministic),
so the checks never cost anything, even if you have set up a Claude key on Colab.

Result dict convention (shared by the lecture and the homework): run_agent / run_workflow return
    {"answer": text of the last reply if the run ended normally (else None), "llm_calls": int,
     "tool_calls": int, "input_tokens": int, "output_tokens": int, "trace": [one record per tool call],
     "stop_reason": stop_reason of the last call,
     "status": "answered" | "refused" | "truncated" | "max_steps", ...}
run_agent also returns "messages" (the full conversation history).
"""
import inspect
import json
import re
from collections import Counter

from . import report
from .. import agents, tr

RESULT_KEYS = ("answer", "llm_calls", "tool_calls", "input_tokens", "output_tokens", "trace", "status")

STATUSES = ("answered", "refused", "truncated", "max_steps")
"""How a run ended: answered normally (end_turn), refused (refusal), truncated (max_tokens), or used up max_steps."""

_FAULTS = ("wrong_tool", "bad_args", "early_stop", "hallucination", "format_mismatch")
_STOP_FAULTS = ("refusal", "truncated", "loop")


def _categories():
    """The five failure-analysis categories (each failure gets one main cause), in the current language."""
    names = agents._fault_category()
    return tuple(names[f] for f in _FAULTS)


def _stop_categories():
    """The three ways a run can end abnormally: counted separately by status, not part of the five categories."""
    names = agents._stop_category()
    return tuple(names[f] for f in _STOP_FAULTS)


def __getattr__(name):
    """CATEGORIES and STOP_CATEGORIES are read when used, so they follow set_language() (PEP 562)."""
    if name == "CATEGORIES":
        return _categories()
    if name == "STOP_CATEGORIES":
        return _stop_categories()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _labels():
    return {**agents._fault_category(), **agents._stop_category()}


def _decision_rules():
    return tr(
        "先看这次运行怎样结束：拒答（status 'refused'）、截断（'truncated'）、超步数（'max_steps'）单独计数。"
        "其余的按顺序判断，第一条成立的就是主因：①答案内容其实对了、只是判分器没认出来 → 格式不匹配；"
        "②调用了不该用的工具（算术题去查维基、事实题去用计算器；workflow 里路由走错分支）→ 工具选择错误；"
        "③工具选对了，但传进去的参数错了（表达式列错、检索词查不到所需条目）→ 参数错误；"
        "④还没拿到所需信息（或没做完所需的计算）就给出答案 → 提前结束；"
        "⑤观察结果里已经有正确信息，答案却与之矛盾或凭空捏造 → 幻觉/编造",
        "First look at how the run ended: refusal (status 'refused'), truncated ('truncated'), and max steps "
        "('max_steps') are counted separately. For the rest, check in this order; the first that holds is the "
        "main cause: (1) the answer's content is actually right, the grader just didn't recognize it -> format "
        "mismatch; (2) it called a tool it shouldn't have (searched Wikipedia for an arithmetic question, used "
        "the calculator for a fact question; in the workflow, the router took the wrong branch) -> wrong tool; "
        "(3) the right tool, but the wrong arguments (a wrong expression, a search query that can't find the "
        "needed article) -> bad arguments; (4) it answered before it had the needed information (or before "
        "finishing the needed calculation) -> early stop; (5) the observations already contain the right "
        "information, but the answer contradicts it or makes something up -> hallucination")


def _aliases():
    """Accepted spellings of each category, after _canon_label's normalization. Chinese names are
    accepted while the course language is Chinese; English names always."""
    return {
        "wrong_tool": [*tr(["工具选择错误", "选错工具", "工具选择", "工具错误", "路由错误"], []),
                       "wrongtool", "toolselection", "toolchoice", "wrongtoolselection"],
        "bad_args": [*tr(["参数错误", "参数", "参数有误", "输入错误"], []),
                     "badargs", "badarguments", "wrongarguments", "argumenterror", "wrongargs"],
        "early_stop": [*tr(["提前结束", "过早结束", "提前停止", "过早停止"], []),
                       "earlystop", "prematurestop", "premature", "earlystopping"],
        "hallucination": [*tr(["幻觉编造", "幻觉", "编造"], []),
                          "hallucination", "fabrication", "hallucinated", "hallucinationfabrication"],
        "format_mismatch": [*tr(["格式不匹配", "格式错误", "格式", "标签歧义"], []),
                            "formatmismatch", "format", "labelambiguity", "answerformat"],
        "refusal": [*tr(["拒答", "拒绝回答", "拒绝"], []), "refusal", "refused", "refuse"],
        "truncated": [*tr(["截断", "被截断", "输出截断"], []), "truncated", "truncation", "maxtokens"],
        "loop": [*tr(["超步数", "超出步数", "步数耗尽", "用完步数", "死循环", "循环", "重复调用"], []),
                 "maxsteps", "loop", "looping", *tr(["推理错误"], [])],
    }


_EXERCISE_CASES = {"A": ("f10", "early_stop"), "B": ("a09", "bad_args"), "C": ("f04", "wrong_tool"),
                   "D": ("f05", "hallucination"), "E": ("a02", "format_mismatch")}

_ALLOWED_TOOL_KEYS = {"name", "description", "input_schema", "strict", "cache_control", "type",
                      "input_examples", "eager_input_streaming", "defer_loading", "allowed_callers"}


def _items():
    return {it["id"]: it for it in agents.load_eval()}


def _canon_label(label):
    # strip whitespace and separators, including the Chinese enumeration comma, comma, parentheses, and colon
    s = re.sub(r"[\s_\-/\u3001\uff0c,\uff08\uff09()\uff1a:]+", "", str(label).strip().lower())
    for fault, names in _aliases().items():
        if s in names:
            return fault
    return None


# ---------- tool definitions ----------
def tool_schema(d):
    """Check a tool definition dict: name, description, input_schema (type object, every parameter in
    properties has a type and a description, required, additionalProperties: False). For tool names the
    toolkit already has, also check that the parameter names match the Python function."""
    name = tr("工具定义（JSON schema）", "tool definition (JSON schema)")
    if not isinstance(d, dict):
        return report(name, False, tr(f"工具定义应是 dict，实际是 {type(d).__name__}",
                                      f"the tool definition should be a dict, got {type(d).__name__}"))
    extra = set(d) - _ALLOWED_TOOL_KEYS
    if extra:
        return report(name, False, tr(f"出现了 API 不认识的顶层字段 {sorted(extra)}",
                                      f"top-level fields the API doesn't know: {sorted(extra)}"),
                      tr("顶层只需要 name、description、input_schema 三个字段（参数写在 input_schema 里）",
                         "the top level needs only three fields: name, description, input_schema "
                         "(the parameters go inside input_schema)"))
    try:
        json.dumps(d)
    except (TypeError, ValueError) as e:
        return report(name, False, tr(f"不能序列化成 JSON：{e}", f"can't be serialized to JSON: {e}"),
                      tr("只用 dict、list、str、数字、True/False", "use only dict, list, str, numbers, True/False"))
    tname = d.get("name")
    if not isinstance(tname, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", tname):
        return report(name, False, tr(f"name 应是 1–128 个字母、数字、下划线或连字符，实际 {tname!r}",
                                      f"name should be 1-128 letters, digits, underscores, or hyphens, "
                                      f"got {tname!r}"))
    desc = d.get("description")
    if not isinstance(desc, str) or len(desc.strip()) < 20:
        return report(name, False, tr("description 太短或缺失", "description is missing or too short"),
                      tr("描述是模型决定'何时、怎样'用这个工具的唯一依据：写清它做什么、接受什么、返回什么、"
                         "什么时候该用（HF Agents Course 列的工具组成：文字描述、可调用对象、带类型的参数、"
                         "可选的带类型输出）",
                         "the description is all the model has to decide when and how to use this tool: say "
                         "what it does, what it accepts, what it returns, and when to use it (the parts of a "
                         "tool listed by the HF Agents Course: a text description, a callable, typed arguments, "
                         "and optionally typed outputs)"))
    schema = d.get("input_schema")
    if not isinstance(schema, dict):
        return report(name, False, tr("缺少 input_schema（一个 JSON Schema 对象）",
                                      "input_schema (a JSON Schema object) is missing"),
                      tr("注意字段名是 input_schema，不是 parameters（那是别家 API 的写法）",
                         "note the field name is input_schema, not parameters (that's another vendor's API)"))
    if schema.get("type") != "object":
        return report(name, False, tr(f"input_schema 的 type 应为 \"object\"，实际 {schema.get('type')!r}",
                                      f"input_schema's type should be \"object\", got {schema.get('type')!r}"))
    props = schema.get("properties")
    if not isinstance(props, dict) or not props:
        return report(name, False, tr("input_schema 里缺少 properties（每个参数一项）",
                                      "input_schema has no properties (one entry per parameter)"))
    for pname, spec in props.items():
        if not isinstance(spec, dict) or "type" not in spec:
            return report(name, False, tr(f"参数 {pname!r} 缺少 type", f"parameter {pname!r} has no type"),
                          tr("例如 {\"type\": \"string\", \"description\": ...}",
                             "e.g. {\"type\": \"string\", \"description\": ...}"))
        if not str(spec.get("description", "")).strip():
            return report(name, False, tr(f"参数 {pname!r} 缺少 description",
                                          f"parameter {pname!r} has no description"),
                          tr("给参数写一句说明和一个例子，能显著减少模型传错参数",
                             "a one-sentence description and an example for each parameter cut down "
                             "wrong arguments a lot"))
    req = schema.get("required")
    if not isinstance(req, list) or not req or not set(req) <= set(props):
        return report(name, False, tr(f"required 应是 properties 里参数名的非空列表，实际 {req!r}",
                                      f"required should be a non-empty list of parameter names from "
                                      f"properties, got {req!r}"))
    if schema.get("additionalProperties") is not False:
        return report(name, False, tr("input_schema 里应写 \"additionalProperties\": False",
                                      "input_schema should have \"additionalProperties\": False"),
                      tr("禁止模型编造 schema 之外的参数；这也是 strict 模式的前提（Python 里写 False，不是 false）",
                         "it stops the model from inventing parameters outside the schema, and strict mode "
                         "requires it (write False in Python, not false)"))
    fn = agents.TOOL_FUNCTIONS.get(tname)
    if fn is not None:
        params = inspect.signature(fn).parameters
        needed = [p for p, v in params.items() if v.default is inspect.Parameter.empty]
        if set(req) != set(needed) or not set(props) <= set(params):
            return report(name, False,
                          tr(f"工具包里的 {tname}() 需要参数 {needed}，你的 schema 声明的是 {sorted(props)}"
                             f"（required {req}）",
                             f"the toolkit's {tname}() needs the parameters {needed}, your schema declares "
                             f"{sorted(props)} (required {req})"),
                          tr(f"模型给出的 input 会被直接展开成 {tname}(**block.input)，参数名必须一模一样",
                             f"the model's input is unpacked directly as {tname}(**block.input), so the "
                             f"parameter names must match exactly"))
    return report(name, True)


# ---------- running one tool_use block ----------
def tool_result_block(fn):
    """fn(block) -> tool_result dict. Checks: type, tool_use_id equal to block.id, content is the tool's
    output as a string; when the tool fails (an unsafe expression, an unknown tool name) it doesn't raise
    but returns a result with is_error=True."""
    name = tr("执行 tool_use 并构造 tool_result", "run a tool_use and build the tool_result")
    cases = [
        (agents.ToolUseBlock(type="tool_use", id="toolu_ck_001", name="calculator",
                             input={"expression": "2 * (3 + 4)"}), "14", False),
        (agents.ToolUseBlock(type="tool_use", id="toolu_ck_002", name="wiki_search",
                             input={"query": "Marie Curie Nobel Prize"}), "1911", False),
        (agents.ToolUseBlock(type="tool_use", id="toolu_ck_003", name="calculator",
                             input={"expression": "__import__('os').system('echo hacked')"}), None, True),
        (agents.ToolUseBlock(type="tool_use", id="toolu_ck_004", name="weather",
                             input={"city": "Paris"}), None, True),
    ]
    for block, want_in, want_error in cases:
        try:
            out = fn(block)
        except NotImplementedError:
            return report(name, False, tr("函数还没有实现（仍是 NotImplementedError）",
                                          "the function isn't implemented yet (still NotImplementedError)"))
        except Exception as e:  # noqa: BLE001
            return report(name, False,
                          tr(f"处理 {block.name}({block.input}) 时把异常 {type(e).__name__}: {e} 抛了出来",
                             f"handling {block.name}({block.input}) raised {type(e).__name__}: {e}"),
                          tr("工具出错是正常情况：用 try/except 接住异常，返回一个标了 is_error 的 tool_result"
                             "（错误信息写进 content），让模型看到错误后自己调整",
                             "tool errors are normal: catch the exception with try/except and return a "
                             "tool_result marked is_error (with the error message in content), so the model "
                             "sees the error and can adjust"))
        if not isinstance(out, dict):
            return report(name, False, tr(f"应返回一个 dict，实际是 {type(out).__name__}",
                                          f"should return a dict, got {type(out).__name__}"))
        if out.get("type") != "tool_result":
            return report(name, False, tr(f"type 应为 'tool_result'，实际 {out.get('type')!r}",
                                          f"type should be 'tool_result', got {out.get('type')!r}"))
        if out.get("tool_use_id") != block.id:
            return report(name, False, tr(f"tool_use_id 应等于 block.id（{block.id}），实际 {out.get('tool_use_id')!r}",
                                          f"tool_use_id should equal block.id ({block.id}), "
                                          f"got {out.get('tool_use_id')!r}"),
                          tr("API 靠这个 id 把结果和对应的那次调用配对；并行调用时尤其重要",
                             "the API uses this id to pair each result with its call; it matters most with "
                             "parallel calls"))
        content = out.get("content")
        if isinstance(content, list):
            content = "".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
        if not isinstance(content, str) or not content:
            return report(name, False, tr(f"content 应是非空字符串（工具输出），实际 {out.get('content')!r}",
                                          f"content should be a non-empty string (the tool output), "
                                          f"got {out.get('content')!r}"),
                          tr("content=str(结果)", "content=str(result)"))
        if bool(out.get("is_error", False)) != want_error:
            if want_error:
                return report(name, False, tr(f"{block.name}({block.input}) 应该失败，但结果里没有 is_error=True",
                                              f"{block.name}({block.input}) should fail, but the result has no "
                                              f"is_error=True"),
                              tr("出错的工具调用要标 is_error=True（并把错误信息写进 content）",
                                 "mark a failed tool call with is_error=True (and put the error message in content)"))
            return report(name, False, tr(f"{block.name}({block.input}) 正常执行，却被标成了 is_error",
                                          f"{block.name}({block.input}) ran fine but was marked is_error"))
        if want_in is not None and want_in not in content:
            return report(name, False, tr(f"{block.name}({block.input}) 的 content 里应包含 {want_in!r}，实际 {content!r}",
                                          f"the content of {block.name}({block.input}) should contain "
                                          f"{want_in!r}, got {content!r}"),
                          tr("用 agents.TOOL_FUNCTIONS[block.name](**block.input) 调用工具",
                             "call the tool with agents.TOOL_FUNCTIONS[block.name](**block.input)"))
    return report(name, True)


# ---------- the ReAct loop ----------
def _check_result(name, res, llm, item, want_calls, want_tools):
    if not isinstance(res, dict):
        return report(name, False, tr(f"应返回一个 dict，实际是 {type(res).__name__}",
                                      f"should return a dict, got {type(res).__name__}"),
                      tr(f"返回 {{{', '.join(repr(k) for k in RESULT_KEYS)}}} 这些键",
                         f"return the keys {{{', '.join(repr(k) for k in RESULT_KEYS)}}}"))
    missing = [k for k in RESULT_KEYS if k not in res]
    if missing:
        return report(name, False, tr(f"返回的 dict 缺少键 {missing}", f"the returned dict is missing the keys {missing}"),
                      tr("status 记录这次运行怎样结束：'answered'、'refused'、'truncated' 或 'max_steps'",
                         "status records how the run ended: 'answered', 'refused', 'truncated', or 'max_steps'")
                      if "status" in missing else None)
    if not agents.grade(item, res["answer"]):
        hint = tr("最后一条回复里应有 'Final answer: ...'；把 response.content 里所有 text 块的文字拼起来作为答案",
                  "the last reply should contain 'Final answer: ...'; join the text of all the text blocks in "
                  "response.content to get the answer")
        miss = llm.log[-1].get("missing_evidence") if llm.log else None
        if miss:
            hint = tr(f"mock 在工具结果里没看到应有的 {miss}，所以只能瞎猜——检查工具是否真的执行了、"
                      "结果是否放进了 tool_result 的 content",
                      f"the mock didn't see the expected {miss} in the tool results, so it had to guess; check "
                      "that the tools actually ran and that their results went into the tool_result content")
        return report(name, False, tr(f"题 {item['id']} 的答案不对：{res['answer']!r}（标准答案 {item['gold']}）",
                                      f"question {item['id']}: wrong answer {res['answer']!r} "
                                      f"(gold answer {item['gold']})"), hint)
    if res["status"] != "answered":
        return report(name, False, tr(f"题 {item['id']}：正常作答时 status 应为 'answered'，实际 {res['status']!r}",
                                      f"question {item['id']}: after a normal answer status should be "
                                      f"'answered', got {res['status']!r}"),
                      tr("stop_reason == 'end_turn' 时记 status = 'answered'",
                         "when stop_reason == 'end_turn', set status = 'answered'"))
    if not (res["llm_calls"] == llm.n_calls == want_calls):
        return report(name, False,
                      tr(f"题 {item['id']}：标准轨迹应调用模型 {want_calls} 次；mock 实际被调用 {llm.n_calls} 次，"
                         f"你记录的 llm_calls = {res['llm_calls']}",
                         f"question {item['id']}: the reference trajectory calls the model {want_calls} times; "
                         f"the mock was actually called {llm.n_calls} times, and you recorded "
                         f"llm_calls = {res['llm_calls']}"),
                      tr("每次 create() 记一次；stop_reason 不是 'tool_use' 时就该结束循环",
                         "count one per create(); end the loop as soon as stop_reason isn't 'tool_use'"))
    if res["tool_calls"] != want_tools or len(res["trace"]) != want_tools:
        return report(name, False,
                      tr(f"题 {item['id']}：应执行 {want_tools} 次工具，你记录 tool_calls = {res['tool_calls']}、"
                         f"trace 里 {len(res['trace'])} 条",
                         f"question {item['id']}: tools should run {want_tools} times; you recorded "
                         f"tool_calls = {res['tool_calls']} and {len(res['trace'])} trace entries"),
                      tr("一个回复里可能有多个 tool_use 块（并行调用），每个都要执行、都要记一次",
                         "one reply can contain several tool_use blocks (parallel calls); run each one and "
                         "count each one"))
    if res["input_tokens"] != llm.total_input_tokens or res["output_tokens"] != llm.total_output_tokens:
        return report(name, False,
                      tr(f"题 {item['id']}：token 合计应为 输入 {llm.total_input_tokens} / 输出 {llm.total_output_tokens}，"
                         f"你记录的是 {res['input_tokens']} / {res['output_tokens']}",
                         f"question {item['id']}: token totals should be input {llm.total_input_tokens} / "
                         f"output {llm.total_output_tokens}, you recorded {res['input_tokens']} / "
                         f"{res['output_tokens']}"),
                      tr("每次调用后累加 response.usage.input_tokens 与 response.usage.output_tokens",
                         "after each call, add response.usage.input_tokens and response.usage.output_tokens"))
    return True


def _history_problem(msgs):
    """Whether the conversation history follows the recommended pattern. The real API accepts both
    patterns below without an error (and so does MockLLM), but each has a cost."""
    prev = None
    for m in msgs:
        role = m.get("role") if isinstance(m, dict) else None
        if role == prev == "user":
            return (tr("同一轮的 tool_result 被拆成了几条相邻的 user 消息",
                       "one turn's tool_results were split across several adjacent user messages"),
                    tr("真实 API 会把相邻的 user 消息合并成一轮、不报错，但这样会让模型以后更少并行调用；"
                       "把这一轮的全部 tool_result 放进同一条 user 消息",
                       "the real API merges adjacent user messages into one turn without an error, but this "
                       "makes the model call tools in parallel less often later; put all of the turn's "
                       "tool_results in one user message"))
        if role == "assistant":
            types = [agents._btype(b) for b in agents._blocks(m.get("content"))]
            if "tool_use" in types and "thinking" not in types:
                return (tr("assistant 消息没有原样追加：thinking 块被删掉了",
                           "the assistant message wasn't appended unchanged: its thinking block was removed"),
                        tr("真实 API 不会因此报错，但模型会丢掉那一轮的推理；直接追加 response.content",
                           "the real API won't raise an error, but the model loses that turn's reasoning; "
                           "append response.content directly"))
        prev = role
    return None


def _run(name, fn, *args, **kwargs):
    try:
        return True, fn(*args, **kwargs)
    except NotImplementedError:
        report(name, False, tr("函数还没有实现（仍是 NotImplementedError）",
                               "the function isn't implemented yet (still NotImplementedError)"))
    except agents.MockBadRequestError as e:
        report(name, False, tr(f"请求被 API 拒绝了——{e}", f"the API rejected the request: {e}"))
    except agents.MockLoopGuardError as e:
        report(name, False, str(e), tr("for step in range(max_steps): ... 循环结束仍没有答案就返回 answer=None",
                                       "for step in range(max_steps): ... and if the loop ends without an "
                                       "answer, return answer=None"))
    except Exception as e:  # noqa: BLE001
        report(name, False, tr(f"运行时出错 {type(e).__name__}: {e}", f"error while running: {type(e).__name__}: {e}"),
               tr("先读报错的最后一行；常见原因：把 block 当 dict 用（应写 block.type、block.id）、"
                  "忘了 block.input 已经是 dict",
                  "read the last line of the error first; common causes: treating a block as a dict (write "
                  "block.type, block.id) or forgetting that block.input is already a dict"))
    return False, None


def react_loop(fn):
    """fn(question, llm, max_steps=8) -> result dict (see the module docstring). Runs 3 questions on
    MockLLM (sequential calls, parallel calls, a text answer), checks how the conversation history is
    built, then checks the three abnormal endings: max_steps used up, refusal, and truncation (max_tokens)."""
    name = tr("ReAct 循环", "ReAct loop")
    items = _items()
    raw = {it["id"]: it for it in agents._eval_raw()["items"]}
    for qid in ("a03", "f06", "f03"):
        item, llm = items[qid], agents.MockLLM()
        ok, res = _run(name, fn, item["question"], llm, max_steps=8)
        if not ok:
            return False
        want_calls = len(raw[qid]["mock"]["agent"])
        if _check_result(name, res, llm, item, want_calls, item["ref_tool_calls"]) is not True:
            return False
        msgs = res.get("messages")
        if not isinstance(msgs, list) or not msgs or msgs[0].get("role") != "user":
            return report(name, False, tr("结果里的 messages 应是完整的对话历史（第一条是 user 的问题）",
                                          "messages in the result should be the full conversation history "
                                          "(the first one is the user's question)"))
        problem = _history_problem(msgs)
        if problem:
            return report(name, False, tr(f"题 {qid}：{problem[0]}", f"question {qid}: {problem[0]}"), problem[1])
    llm = agents.MockLLM(faults="loop")
    ok, res = _run(name, fn, items["a01"]["question"], llm, max_steps=3)
    if not ok:
        return False
    if llm.n_calls != 3:
        return report(name, False, tr(f"模型一直要求调用工具时，max_steps=3 应恰好调用 3 次，实际 {llm.n_calls} 次",
                                      f"when the model keeps asking for tools, max_steps=3 should make exactly "
                                      f"3 calls, got {llm.n_calls}"),
                      tr("最大步数保护：for step in range(max_steps)", "maximum-step guard: for step in range(max_steps)"))
    if not isinstance(res, dict) or res.get("answer") or agents.grade(items["a01"], res.get("answer")):
        return report(name, False, tr("达到最大步数时不应该返回答案——这时根本没有答案，answer 应为 None",
                                      "don't return an answer when max_steps is reached: there is no answer "
                                      "then, so answer should be None"))
    if res.get("status") != "max_steps":
        return report(name, False, tr(f"用完 max_steps 时 status 应为 'max_steps'，实际 {res.get('status')!r}",
                                      f"when max_steps is used up status should be 'max_steps', "
                                      f"got {res.get('status')!r}"),
                      tr("循环正常走完（没有 return）之后记 status = 'max_steps'",
                         "after the loop runs to the end (without returning), set status = 'max_steps'"))
    for fault, qid, status, what in (("refusal", "f01", "refused",
                                      tr("模型拒答（stop_reason == 'refusal'）",
                                         "the model refuses (stop_reason == 'refusal')")),
                                     ("truncated", "a05", "truncated",
                                      tr("回复被截断（stop_reason == 'max_tokens'）",
                                         "the reply is truncated (stop_reason == 'max_tokens')"))):
        llm = agents.MockLLM(faults=fault)
        ok, res = _run(name, fn, items[qid]["question"], llm, max_steps=8)
        if not ok:
            return False
        if llm.n_calls != 1 or not isinstance(res, dict) or res.get("answer"):
            return report(name, False, tr(f"{what}时应立即结束，answer 为 None",
                                          f"when {what}, the run should end at once with answer None"),
                          tr("content 里可能只剩中断前的半句话，它不是答案：只在 stop_reason == 'end_turn' 时取文字作答案",
                             "content may hold only half a sentence from before the stop, and that isn't an "
                             "answer: take the text as the answer only when stop_reason == 'end_turn'"))
        if res.get("status") != status:
            return report(name, False, tr(f"{what}时 status 应为 {status!r}，实际 {res.get('status')!r}",
                                          f"when {what}, status should be {status!r}, got {res.get('status')!r}"),
                          tr("按 stop_reason 记录这次运行怎样结束：end_turn → 'answered'，refusal → 'refused'，"
                             "max_tokens → 'truncated'",
                             "record how the run ended from stop_reason: end_turn -> 'answered', "
                             "refusal -> 'refused', max_tokens -> 'truncated'"))
    return report(name, True)


# ---------- the fixed-step workflow ----------
def workflow(fn):
    """fn(question, llm) -> result dict. Checks the answers, call counts, and fixed step order on 3
    questions: arithmetic route -> expression -> answer; lookup route -> query -> expression -> answer."""
    name = tr("固定步骤的 workflow", "fixed-step workflow")
    items = _items()
    for qid in ("a05", "f02", "f07"):
        item, llm = items[qid], agents.MockLLM()
        ok, res = _run(name, fn, item["question"], llm)
        if not ok:
            return False
        steps = [e.get("step") for e in llm.log]
        want = (["route", "query", "expression", "answer"] if item["type"] == "lookup"
                else ["route", "expression", "answer"])
        if steps != want:
            return report(name, False, tr(f"题 {qid}（{item['type']}）的步骤顺序应为 {want}，实际 {steps}",
                                          f"question {qid} ({item['type']}): the steps should be {want}, got {steps}"),
                          tr("每一步用 agents.WORKFLOW_PROMPTS[步骤名] 作 system，不传 tools；"
                             "路由结果含 LOOKUP 才做检索",
                             "use agents.WORKFLOW_PROMPTS[step name] as the system prompt of each step, with no "
                             "tools; search only if the route result contains LOOKUP"))
        want_tools = {"a05": 1, "f02": 1, "f07": 3}[qid]
        if _check_result(name, res, llm, item, len(want), want_tools) is not True:
            return False
    llm = agents.MockLLM(faults="refusal")
    ok, res = _run(name, fn, items["f02"]["question"], llm)
    if not ok:
        return False
    if not isinstance(res, dict) or res.get("answer") or res.get("status") != "refused":
        got_answer = res.get('answer') if isinstance(res, dict) else res
        got_status = res.get('status') if isinstance(res, dict) else None
        return report(name, False,
                      tr("某一步被拒答（stop_reason == 'refusal'）时，answer 应为 None、status 应为 'refused'"
                         f"；实际 answer = {got_answer!r}、status = {got_status!r}",
                         "when a step is refused (stop_reason == 'refusal'), answer should be None and status "
                         f"'refused'; got answer = {got_answer!r}, status = {got_status!r}"),
                      tr("ask() 里检查 stop_reason：不是 'end_turn' 就记下 status，并且不把半截文字当输出",
                         "check stop_reason inside ask(): if it isn't 'end_turn', record the status and don't "
                         "use the partial text as output"))
    return report(name, True)


# ---------- the evaluation table ----------
_SUMMARY_COLS = {"accuracy": "correct", "mean_llm_calls": "llm_calls", "mean_tool_calls": "tool_calls",
                 "mean_input_tokens": "input_tokens", "mean_output_tokens": "output_tokens"}


def eval_table(results, summary=None):
    """results = {"agent": [record, ...], "workflow": [...], ...}; each record has id, answer, correct,
    llm_calls, tool_calls, input_tokens, output_tokens. Each system must cover all 20 questions, with the
    same number of repetitions (>= 1) per question. correct must agree with agents.grade. An API call that
    still failed after retries may be recorded with an "error" (the error message): its answer should be
    None and correct False, and it is counted separately. Optional summary (DataFrame or dict, rows =
    systems): checks that accuracy, mean_llm_calls, mean_tool_calls, mean_input_tokens, and
    mean_output_tokens agree with the records."""
    name = tr("评测结果表", "evaluation table")
    items = _items()
    if not isinstance(results, dict) or not {"agent", "workflow"} <= set(results):
        return report(name, False, tr("results 应是至少含 'agent' 与 'workflow' 两个键的 dict",
                                      "results should be a dict with at least the keys 'agent' and 'workflow'"))
    means, errors = {}, {}
    for system, recs in results.items():
        if not isinstance(recs, list) or not recs:
            return report(name, False, tr(f"results[{system!r}] 应是非空的记录列表",
                                          f"results[{system!r}] should be a non-empty list of records"))
        for r in recs:
            if not isinstance(r, dict):
                return report(name, False, tr(f"results[{system!r}] 里的记录应是 dict",
                                              f"the records in results[{system!r}] should be dicts"))
            need = {"id", "answer", "correct", *(_SUMMARY_COLS.values())} - set(r)
            if need:
                return report(name, False, tr(f"results[{system!r}] 的记录缺少字段 {sorted(need)}",
                                              f"a record in results[{system!r}] is missing the fields {sorted(need)}"))
            if r["id"] not in items:
                return report(name, False, tr(f"未知的题号 {r['id']!r}", f"unknown question id {r['id']!r}"))
            if not isinstance(r["correct"], bool):
                return report(name, False, tr(f"correct 应是 True/False，实际 {r['correct']!r}",
                                              f"correct should be True/False, got {r['correct']!r}"))
            if r.get("error"):
                if r["answer"] is not None or r["correct"] is not False:
                    return report(name, False, tr(f"{system} / {r['id']}：API 出错的记录应 answer=None、correct=False",
                                                  f"{system} / {r['id']}: a record of an API error should have "
                                                  f"answer=None and correct=False"))
                errors[system] = errors.get(system, 0) + 1
            if r["correct"] != agents.grade(items[r["id"]], r["answer"]):
                return report(name, False, tr(f"{system} / {r['id']}：correct={r['correct']}，但按 agents.grade "
                                              f"判分的结果相反（answer = {r['answer']!r}）",
                                              f"{system} / {r['id']}: correct={r['correct']}, but agents.grade "
                                              f"says the opposite (answer = {r['answer']!r})"),
                              tr("统一用 agents.grade(item, answer) 判分，不要自己比字符串",
                                 "always grade with agents.grade(item, answer); don't compare strings yourself"))
            for k in ("llm_calls", "tool_calls", "input_tokens", "output_tokens"):
                if not isinstance(r[k], int) or isinstance(r[k], bool) or r[k] < 0:
                    return report(name, False, tr(f"{system} / {r['id']}：{k} 应是非负整数，实际 {r[k]!r}",
                                                  f"{system} / {r['id']}: {k} should be a non-negative integer, "
                                                  f"got {r[k]!r}"))
        counts = Counter(r["id"] for r in recs)
        if set(counts) != set(items) or len(set(counts.values())) != 1:
            missing = sorted(set(items) - set(counts))
            return report(name, False, tr(f"results[{system!r}] 应覆盖全部 20 道题且每题次数相同；"
                                          f"缺 {missing}，次数分布 {sorted(set(counts.values()))}",
                                          f"results[{system!r}] should cover all 20 questions the same number of "
                                          f"times each; missing {missing}, counts per question "
                                          f"{sorted(set(counts.values()))}"))
        means[system] = {col: sum(float(r[key]) for r in recs) / len(recs) for col, key in _SUMMARY_COLS.items()}
    if summary is not None:
        for system, row in means.items():
            for col, want in row.items():
                try:
                    got = float(summary.loc[system, col]) if hasattr(summary, "loc") else float(summary[system][col])
                except (KeyError, TypeError, ValueError):
                    return report(name, False, tr(f"summary 里找不到 系统 {system!r} 的 {col!r}",
                                                  f"summary has no {col!r} for the system {system!r}"),
                                  tr(f"summary 的行是系统名，列是 {list(_SUMMARY_COLS)}",
                                     f"summary's rows are system names and its columns are {list(_SUMMARY_COLS)}"))
                if abs(got - want) > 1e-6 * max(1.0, abs(want)):
                    return report(name, False, tr(f"summary[{system!r}][{col!r}] = {got:.4f}，按记录算应为 {want:.4f}",
                                                  f"summary[{system!r}][{col!r}] = {got:.4f}, but the records "
                                                  f"give {want:.4f}"))
    if errors:
        print(tr("   注意：有 API 调用重试后仍失败的记录（按答错计入准确率，报告里要单独写明）："
                 + "，".join(f"{s} {n} 条" for s, n in errors.items()),
                 "   Note: some API calls still failed after retries (they count as wrong in the accuracy; "
                 "report them separately): " + ", ".join(f"{s} {n}" for s, n in errors.items())))
    return report(name, True)


# ---------- failure analysis ----------
def failure_case(case_id):
    """For the exercises: return (question, a MockLLM with some fault injected). Work out the fault type
    yourself by reading the trace (this MockLLM's faults attribute only shows "custom" and won't tell you)."""
    if case_id not in _EXERCISE_CASES:
        raise KeyError(tr(f"练习里的案例编号是 {sorted(_EXERCISE_CASES)}",
                          f"the exercise case ids are {sorted(_EXERCISE_CASES)}"))
    qid, fault = _EXERCISE_CASES[case_id]
    return _items()[qid], agents.MockLLM(faults={"agent": {qid: fault}})


def _expected_fault(case_id):
    if case_id in _EXERCISE_CASES:
        return _EXERCISE_CASES[case_id][1]
    if isinstance(case_id, str) and "/" in case_id:
        system, qid = case_id.split("/", 1)
        return agents._HOMEWORK_FAULTS.get(system, {}).get(qid)
    return None


def failure_category(label, case_id):
    """label: the failure category you chose (one of the five categories, or one of the abnormal endings:
    refusal / truncated / max steps; Chinese names are accepted too while the course language is Chinese);
    case_id: "A"-"E" from the exercises, or a "system/question id" such as "agent/a01" or "workflow/a10"
    from the homework's mock evaluation (make_backend(mock_faults="homework"))."""
    name = tr(f"失败类别（{case_id}）", f"failure category ({case_id})")
    fault = _expected_fault(case_id)
    if fault is None:
        return report(name, False, tr(f"{case_id!r} 不是一个注入了故障的案例", f"{case_id!r} isn't a case with an injected fault"),
                      tr("练习里的编号是 A–E；作业里写成 '系统/题号'，而且只标注 mock 评测里真正答错的题",
                         "the exercise cases are A-E; in the homework write 'system/question id', and label only "
                         "the questions the mock evaluation actually got wrong"))
    got = _canon_label(label)
    if got is None:
        return report(name, False, tr(f"{label!r} 不是五个类别（{'、'.join(_categories())}）之一，"
                                      f"也不是非正常结束（{'、'.join(_stop_categories())}）之一",
                                      f"{label!r} is neither one of the five categories ({', '.join(_categories())}) "
                                      f"nor one of the abnormal endings ({', '.join(_stop_categories())})"))
    return report(name, got == fault, tr(f"你的判断是「{_labels()[got]}」，再读一遍轨迹",
                                         f"you chose \"{_labels()[got]}\"; read the trace again"),
                  _decision_rules())


# ---------- answer normalization ----------
def _match_cases():
    return [
        ("Final answer: 49", 49, tr("最简单的情况", "the simplest case")),
        ("Final answer: 1,953.", 1953, tr("去掉数字里的千位分隔逗号，以及句末的句点",
                                          "remove thousands-separator commas in numbers, and the final period")),
        ("The answer is 378.0", 378, tr("数字按数值比较：378.0 == 378", "numbers compare by value: 378.0 == 378")),
        ("1950 and then 1956", 1956, tr("没有 'Final answer:' 标记时取全文最后一个数",
                                        "without a 'Final answer:' marker, take the last number in the text")),
        ("I think 1950. Final answer: 1956", 1956, tr("有标记时只看最后一个 'Final answer:' 之后的部分",
                                                       "with a marker, look only at what follows the last "
                                                       "'Final answer:'")),
        ("FINAL ANSWER: alexander fleming.", "Alexander Fleming", tr("标记大小写不敏感；文字答案要小写、去标点",
                                                                     "the marker is case-insensitive; text answers "
                                                                     "are lowercased, punctuation removed")),
        ("Final answer: The Nature", "Nature", tr("文字答案要去掉冠词 a / an / the",
                                                  "text answers drop the articles a / an / the")),
        ("Final answer: 15.3%", 15.3, tr("数字后面的 % 或单位不影响取数",
                                         "a % sign or unit after the number doesn't affect extracting it")),
        ("Final answer: 299,792,458 m/s", 299792458, tr("多个千位逗号", "several thousands commas")),
        ("Final answer: 21.31", 21, tr("21.31 不等于 21（容差只吸收浮点误差，默认 1e-6）",
                                       "21.31 is not 21 (the tolerance only absorbs floating-point error, "
                                       "default 1e-6)")),
        ("Final answer: twenty-one", 21, tr("英文数词不算数字——判错，这正是失败分析里的'格式不匹配'",
                                            "a number written as a word isn't a number: wrong, which is exactly "
                                            "the 'format mismatch' of failure analysis")),
        ("Final answer: about 21.3, so 21 full bags", 21, tr("有标记时，标记后出现了两个不同的数（21.3 和 21），判错",
                                                             "with a marker, two different numbers (21.3 and 21) "
                                                             "after it: wrong")),
        ("Final answer: 1953, 1954", 1953, tr("两头下注：标记后有两个不同的数，判错（否则同时写几个候选就能'蒙对'）",
                                              "hedging: two different numbers after the marker, wrong (otherwise "
                                              "writing several candidates at once could 'guess right')")),
        ("Final answer: 1950. Wait - Final answer: 1956", 1956, tr("有两个标记时只看最后一个",
                                                                   "with two markers, only the last one counts")),
        ("", 5, tr("空回答判错", "an empty answer is wrong")),
        (None, 5, tr("None（循环没拿到答案）判错，不能报错", "None (the loop got no answer) is wrong, not an error")),
        ("Final answer: Louis Pasteur", "Alexander Fleming", tr("不同的名字判错", "a different name is wrong")),
    ]


def normalized_match(fn):
    """fn(pred, gold) -> bool. Compared with agents.is_correct on 17 edge cases, one by one."""
    name = tr("答案规范化判分", "grading with answer normalization")
    for pred, gold, why in _match_cases():
        want = agents.is_correct(pred, gold)
        try:
            got = fn(pred, gold)
        except NotImplementedError:
            return report(name, False, tr("函数还没有实现（仍是 NotImplementedError）",
                                          "the function isn't implemented yet (still NotImplementedError)"))
        except Exception as e:  # noqa: BLE001
            return report(name, False, tr(f"my_is_correct({pred!r}, {gold!r}) 出错 {type(e).__name__}: {e}",
                                          f"my_is_correct({pred!r}, {gold!r}) raised {type(e).__name__}: {e}"),
                          tr("先处理 pred 为 None 或空字符串的情况", "handle pred being None or an empty string first"))
        if not isinstance(got, bool) or got != want:
            return report(name, False, tr(f"my_is_correct({pred!r}, {gold!r}) 应返回 {want}，实际 {got!r}",
                                          f"my_is_correct({pred!r}, {gold!r}) should return {want}, got {got!r}"),
                          why)
    return report(name, True)
