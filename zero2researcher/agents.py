"""Week 19 (AI agents) toolkit: tools, offline corpus, evaluation set, grading, and a MockLLM
with the same interface as the Claude SDK.

What the course teaches (the ReAct loop, the fixed-step workflow, evaluation and failure analysis)
learners write themselves. This module holds only the parts the course doesn't teach but can't do
without:

- Tools: ``calculator`` (safe AST evaluation), ``wiki_search`` / ``wiki_lookup`` (offline Wikipedia
  summaries), and ``live_wiki_summary`` (the online version; it must send a User-Agent; used only
  when a learner chooses to, never in CI).
- Tool definitions: the JSON constants ``CALCULATOR_TOOL`` etc. (``input_schema`` +
  ``additionalProperties: False``).
- Evaluation: ``load_eval()`` (20 questions), ``normalize_answer`` / ``is_correct`` / ``grade``
  (grading after answer normalization).
- Backends: ``MockLLM`` (a deterministic scripted "model", used in CI and when there is no API key)
  and ``make_backend()``.

MockLLM's ``create(model=..., max_tokens=..., messages=..., tools=..., system=...)`` returns an object
with the same shape as the return value of ``anthropic.Anthropic().messages.create(...)``: ``.content``
is a list of blocks (``thinking`` / ``text`` / ``tool_use``; tool_use blocks have ``.id``, ``.name``,
``.input``), plus ``.stop_reason`` and ``.usage.input_tokens`` / ``.usage.output_tokens``. So the same
loop works with MockLLM and with the real Claude.

MockLLM handles requests as closely as it can to the real SDK + API (based on the official docs and
SDK 2.3.0; not tested against the real API with a key):

- What the real SDK already rejects locally (SDK 2.x's ``create()`` has no temperature / top_p /
  top_k; misspelled parameter names) -> ``TypeError``, and the request is never sent;
- What the real API answers with HTTP 400 (sampling parameters smuggled in through ``extra_body``,
  a forced tool_choice, disabling thinking or setting budget_tokens, assistant prefill, a tool_use
  without a tool_result, a tool_result that isn't first, rewriting history that was already sent so
  that thinking blocks become invalid) -> ``MockBadRequestError``. When anthropic is installed it is
  a subclass of ``anthropic.BadRequestError``, so ``except anthropic.BadRequestError`` works for both
  backends;
- What the real API accepts but doesn't recommend (adjacent messages with the same role, which the
  API merges into one turn; one turn's tool_results split across several user messages, which makes
  the model call tools in parallel less often later; thinking blocks dropped when sending the reply
  back, which makes the model lose its earlier reasoning) -> accepted as is, with a single
  ``MockLLMWarning``.

When a request sets ``thinking={"type": "adaptive", "display": "summarized"}``, MockLLM's thinking
blocks hold a one-sentence demo summary of its reasoning (like the real API's summarized display);
without it they are empty strings, like the real API's default (omitted).

MockLLM knows only the 20 questions in ``agent_eval.json``. Each has a pre-written trajectory (which
tool_use or final answer to return at each step of the conversation), and supports fault injection
(early stop, wrong tool, bad arguments, hallucination, format mismatch, plus an endless loop, a
refusal, and truncation) for teaching failure analysis. Its token counts are simulated estimates
based on character counts, and **its accuracy is written into the script; it says nothing about
the ability of any real model**.
"""
import ast
import copy
import email.utils
import hashlib
import importlib.util
import json
import math
import operator
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from functools import lru_cache
from importlib import resources

from . import tr

if importlib.util.find_spec("anthropic") is not None:     # only so that MockBadRequestError can be
    import anthropic as _anthropic                         # a subclass of anthropic.BadRequestError
    try:
        import httpx2 as _httpx                            # anthropic 1.x / 2.x are built on httpx2
    except ImportError:                                    # pragma: no cover -- older SDKs use httpx
        import httpx as _httpx
else:                                                      # pragma: no cover -- without anthropic: a plain exception
    _anthropic = _httpx = None

MODEL = "claude-opus-5-5"
"""The course's default model (Claude Opus 5.5). Don't pass temperature / top_p / top_k in requests, and don't force tool_choice."""

# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------


def _data_path(name):
    return resources.files("zero2researcher") / "datasets" / name


@lru_cache(maxsize=None)
def _eval_raw():
    with _data_path("agent_eval.json").open(encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def _wiki_raw():
    with _data_path("wiki_snippets.json").open(encoding="utf-8") as f:
        return json.load(f)


def load_eval():
    """Return the 20 evaluation questions (list of dict) with fields such as id, type ("arithmetic" /
    "lookup"), question, gold, aliases, tol, source (list of Wikipedia article titles), evidence,
    and min_tool_calls.

    Returns a copy without MockLLM's script (the script is used only inside MockLLM).
    """
    items = copy.deepcopy(_eval_raw()["items"])
    for it in items:
        it.pop("mock", None)
    return items


def load_wiki():
    """The offline Wikipedia corpus: list of {"title", "summary", "url"} (short rewrites of English
    Wikipedia articles, released under CC BY-SA 4.0; attribution and a note on the changes are in the
    license field of wiki_snippets.json)."""
    return copy.deepcopy(_wiki_raw()["articles"])


# ---------------------------------------------------------------------------
# Tool 1: a safe calculator
# ---------------------------------------------------------------------------

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_ABS = 1e100
_MAX_LEN = 200


def _check_size(x):
    if abs(x) > _MAX_ABS:
        raise ValueError("result is too large")
    return x


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"only numbers are allowed, found {node.value!r}")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("number is too large")                  # e.g. 1e999 parses as inf
        return _check_size(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100 or (abs(left) > 1 and abs(right) * math.log10(abs(left)) > 100):
                raise ValueError("power is too large")
        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("division by zero")
        out = _BINOPS[type(node.op)](left, right)
        if isinstance(out, complex):
            raise ValueError("result is not a real number")
        return _check_size(out)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        raise ValueError("'^' is not a power operator here; use ** for powers")
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.FloorDiv, ast.Mod)):
        raise ValueError("'//' and '%' are not supported (no integer division or remainder); "
                         "divide with '/' and round the result yourself")
    raise ValueError("only numbers, + - * / ** and parentheses are allowed "
                     f"(found {type(node).__name__})")


def _format_number(x):
    if isinstance(x, int):
        return str(x)
    x = round(x, 10)
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return repr(x)


def calculator(expression: str) -> str:
    """Safely evaluate an arithmetic expression and return the result as a string (e.g. "14",
    "21.3076923077").

    Only numbers, + - * / **, unary plus/minus, and parentheses are allowed. The expression is parsed
    with ast and evaluated node by node, **never with eval**, so ``__import__('os')``, variable names,
    function calls, and attribute access are all rejected. Every error (including overflow and
    division by zero such as ``0 ** -1``) raises ValueError (catch it in the agent loop and send it
    back to the model as a tool_result with is_error).
    """
    if not isinstance(expression, str):
        raise ValueError(f"expression must be a string, got {type(expression).__name__}")
    expr = expression.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
    if not expr:
        raise ValueError("empty expression")
    if len(expr) > _MAX_LEN:
        raise ValueError(f"expression is longer than {_MAX_LEN} characters")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise ValueError(f"not a valid arithmetic expression: {expression!r}") from None
    try:
        return _format_number(_eval_node(tree))
    except ArithmeticError as e:                    # OverflowError, ZeroDivisionError, ...
        raise ValueError(f"arithmetic error: {e}") from None


# ---------------------------------------------------------------------------
# Tools 2 and 3: offline Wikipedia search
# ---------------------------------------------------------------------------

_STOPWORDS = set("""a an the of in on at and or for to is was were be been by with from as that this
it its what which who whom when where how many much did does do year years first published""".split())


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower()) if t not in _STOPWORDS]


@lru_cache(maxsize=None)
def _wiki_index():
    arts = _wiki_raw()["articles"]
    docs = [(set(_tokens(a["title"])), set(_tokens(a["summary"]))) for a in arts]
    n = len(docs)
    df = {}
    for title_t, summ_t in docs:
        for t in title_t | summ_t:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log(1 + n / c) for t, c in df.items()}
    return arts, docs, idf


def _format_article(a):
    return f"{a['title']}: {a['summary']}"


def wiki_search(query: str, k: int = 3) -> str:
    """Keyword search over the offline Wikipedia summaries. Returns the best k matches at most
    ("Title: summary", one paragraph each, most relevant first).

    Scoring: each query word (stop words removed) counts 2x if it appears in the title and 1x if it
    appears in the summary, times that word's IDF. With no hits at all it returns "No results ..."
    (not an error; the model should search again with different keywords).
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    arts, docs, idf = _wiki_index()
    q = set(_tokens(query))
    scored = []
    for i, (title_t, summ_t) in enumerate(docs):
        s = sum(idf.get(t, 0.0) * (2.0 * (t in title_t) + 1.0 * (t in summ_t)) for t in q)
        if s > 0:
            scored.append((-s, i))
    scored.sort()
    if not scored:
        return f"No results for {query!r}. Try different keywords."
    return "\n\n".join(_format_article(arts[i]) for _, i in scored[:k])


def wiki_lookup(title: str) -> str:
    """Return the summary of one article by its **exact title** (case-insensitive); raise ValueError if there is none."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    want = title.strip().lower().replace("_", " ")
    for a in _wiki_raw()["articles"]:
        if a["title"].lower() == want:
            return _format_article(a)
    raise ValueError(f"No article titled {title!r}. Use wiki_search to find the exact title.")


DEFAULT_USER_AGENT = "Zero2ResearcherCourse/1.0 (educational use)"
"""A generic course identifier with no personal information. Under the Wikimedia User-Agent policy
(https://meta.wikimedia.org/wiki/User-Agent_policy ), replace it with a string that includes your own
contact details when you go online yourself."""

_WIKI_MIN_INTERVAL = 1.0                 # at least 1 second between consecutive requests
_wiki_last_request = [float("-inf")]


def _retry_after_seconds(value, attempt):
    """Parse the Retry-After of a 429 response (seconds or an HTTP date); without one, back off
    exponentially (1, 2, 4 seconds). Wait at most 60 seconds."""
    if value:
        try:
            return min(max(0.0, float(value)), 60.0)
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(value).timestamp()
                return min(max(0.0, when - time.time()), 60.0)
            except (TypeError, ValueError):
                pass
    return float(2 ** attempt)


def live_wiki_summary(title: str, user_agent: str = DEFAULT_USER_AGENT, timeout: float = 10.0,
                      max_retries: int = 3) -> str:
    """Online version of wiki_lookup: calls Wikipedia's REST summary endpoint and returns
    "Title: lead section".

    It **must** send a descriptive User-Agent. Without one, or with a default Python UA
    (``python-requests/...``, ``Python-urllib/...``), Wikipedia always answers 403; copying a
    browser's UA (``Mozilla/5.0 ...``) is explicitly against the API etiquette. The default
    DEFAULT_USER_AGENT is only a generic course identifier (no personal information); under the
    Wikimedia User-Agent policy (https://meta.wikimedia.org/wiki/User-Agent_policy ), replace it with
    a string that includes your own contact details.

    One request at a time, never concurrently: this function keeps at least 1 second between
    consecutive requests; on HTTP 429 (too many requests) it waits for the response's Retry-After and
    retries, at most max_retries times, then raises the HTTPError if it still fails.
    The course CI never calls this function; the default is the offline wiki_search / wiki_lookup.
    """
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise ValueError("pass a descriptive user_agent (Wikipedia rejects requests without one, HTTP 403)")
    ua = user_agent.strip().lower()
    if ua.startswith("python"):
        raise ValueError("Wikipedia rejects default Python user agents (HTTP 403); "
                         "pass a descriptive user_agent")
    if ua.startswith(("mozilla/", "curl/", "wget/")):
        raise ValueError("do not copy a browser or tool user agent; describe your own client, "
                         "see https://meta.wikimedia.org/wiki/User-Agent_policy")
    slug = urllib.parse.quote(title.strip().replace(" ", "_"), safe="")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": user_agent.strip(), "Accept": "application/json"})
    for attempt in range(max_retries + 1):
        wait = _WIKI_MIN_INTERVAL - (time.monotonic() - _wiki_last_request[0])
        if wait > 0:
            time.sleep(wait)
        _wiki_last_request[0] = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:      # noqa: S310 (fixed https host)
                data = json.load(resp)
            return f"{data.get('title', title)}: {data.get('extract', '')}"
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == max_retries:
                raise
            time.sleep(_retry_after_seconds(e.headers.get("Retry-After") if e.headers else None, attempt))
    raise RuntimeError("unreachable")      # pragma: no cover


TOOL_FUNCTIONS = {"calculator": calculator, "wiki_search": wiki_search, "wiki_lookup": wiki_lookup}
"""Tool name -> Python function. To run a tool_use block in the agent loop: ``TOOL_FUNCTIONS[block.name](**block.input)``."""

# ---------------------------------------------------------------------------
# Tool definitions (the tools=[...] passed to messages.create)
# ---------------------------------------------------------------------------

CALCULATOR_TOOL = {
    "name": "calculator",
    "description": ("Evaluate one arithmetic expression and return its numeric value as text. "
                    "Supports numbers, + - * / ** and parentheses only (no variables, functions or units). "
                    "Use it for every arithmetic step instead of computing in your head; "
                    "call it again for each intermediate result you need."),
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {"type": "string",
                           "description": "An arithmetic expression, e.g. '(84 * 2.5) + (60 * 1.5)'."},
        },
        "required": ["expression"],
        "additionalProperties": False,
    },
}

WIKI_SEARCH_TOOL = {
    "name": "wiki_search",
    "description": ("Search a small offline copy of English Wikipedia article summaries by keywords. "
                    "Returns up to 3 matching articles as 'Title: summary' paragraphs, best match first, "
                    "or a 'No results' message. Use it to look up facts such as dates, names and numbers."),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string",
                      "description": "A few keywords, e.g. 'Marie Curie Nobel Prize'."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

WIKI_LOOKUP_TOOL = {
    "name": "wiki_lookup",
    "description": ("Return the summary of one article from the offline Wikipedia copy, given its exact "
                    "title as shown by wiki_search. Returns an error if no article has that title."),
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "The exact article title, e.g. 'Marie Curie'."},
        },
        "required": ["title"],
        "additionalProperties": False,
    },
}

TOOLS = [CALCULATOR_TOOL, WIKI_SEARCH_TOOL, WIKI_LOOKUP_TOOL]

# ---------------------------------------------------------------------------
# Prompts (MockLLM recognizes each workflow step by these constants; the real Claude uses them as is).
# They are English in both course languages, so the model sees the same prompts either way.
# ---------------------------------------------------------------------------

AGENT_SYSTEM = (
    "You answer questions with the help of tools. Use the calculator for every arithmetic step "
    "and wiki_search to look up facts; do not rely on memory for facts. You may call several tools "
    "in one turn when they do not depend on each other. Before each tool call, state in one short "
    "sentence what you are about to do and why. When you are done, reply with one short "
    "sentence and then a last line 'Final answer: <answer>', where <answer> is only a number "
    "(no units, no thousands separators) or a short name.")

DIRECT_SYSTEM = (
    "Answer the question without using any tools. Reply with one short sentence and then a last "
    "line 'Final answer: <answer>', where <answer> is only a number (no units, no thousands "
    "separators) or a short name.")

WORKFLOW_PROMPTS = {
    "route": ("You are a router. Decide whether answering the question needs facts from an encyclopedia "
              "(LOOKUP) or only arithmetic on numbers given in the question (ARITHMETIC). "
              "Reply with exactly one word: LOOKUP or ARITHMETIC."),
    "query": ("Write the encyclopedia search queries needed to answer the question: one short keyword "
              "query per line, at most 2 lines, nothing else."),
    "expression": ("Using only the question and the notes, write ONE arithmetic expression (numbers, "
                   "+ - * / ** and parentheses) whose value answers the question. If no calculation is "
                   "needed, reply NONE. Reply with the expression or NONE only."),
    "answer": ("Answer the question using only the notes. Reply with one short sentence and then a last "
               "line 'Final answer: <answer>', where <answer> is only a number (no units, no thousands "
               "separators) or a short name."),
}

# ---------------------------------------------------------------------------
# Grading: answer normalization
# ---------------------------------------------------------------------------

_NUM = r"(?<![\w.])-?\d+(?:\.\d+)?"
_ARTICLES = {"a", "an", "the"}


def _clean(text):
    text = str(text).replace("−", "-").replace(" ", " ")
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)          # 1,953 -> 1953; 1,2 stays


def extract_final_answer(text):
    """The text after the last "Final answer:" (case-insensitive); the whole text if there is no such marker."""
    if text is None:
        return ""
    text = str(text)
    hits = list(re.finditer(r"final\s+answer\s*[:\uff1a]", text, flags=re.I))      # ASCII or full-width colon
    return (text[hits[-1].end():] if hits else text).strip()


def _canon_number(tok):
    v = float(tok)
    return str(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)


def normalize_answer(s):
    """Normalize a short answer into a comparable string: lowercase, drop punctuation and articles
    (a/an/the), collapse whitespace, remove thousands-separator commas in numbers, and write numbers
    such as "378.0" as "378".

    >>> normalize_answer("The  Eiffel Tower!")
    'eiffel tower'
    >>> normalize_answer("1,953.")
    '1953'
    """
    if s is None:
        return ""
    text = _clean(s).lower()
    out = []
    for tok in re.findall(_NUM + r"|[^\W_]+", text):
        if tok in _ARTICLES:
            continue
        if re.fullmatch(r"-?\d+(?:\.\d+)?", tok):
            tok = _canon_number(tok)
        out.append(tok)
    return " ".join(out)


def _numbers(text):
    return [float(x) for x in re.findall(_NUM, _clean(text))]


def _as_number(gold):
    if isinstance(gold, bool):
        return None
    if isinstance(gold, (int, float)):
        return float(gold)
    if isinstance(gold, str) and re.fullmatch(r"\s*-?\d+(?:\.\d+)?\s*", _clean(gold)):
        return float(_clean(gold))
    return None


def is_correct(pred, gold, tol=None):
    """Decide, after normalization, whether the predicted answer pred equals the gold answer gold.

    1. Take the text after the last "Final answer:" (the whole text if there is no marker);
    2. When gold is a number: remove thousands-separator commas and find all numbers. With a marker,
       the numbers after it must have **exactly one value** (two different numbers, e.g. "1953, 1954",
       "2010-2017", "210 + 90 = 300", mean hedging or not giving just the answer: wrong); without a
       marker, take the **last** number in the text. Correct if it is within tol of gold (default 1e-6).
       "15.3%", "300 km", "1,953." all match; "twenty-one" and "about 21.3, so 21" don't;
    3. When gold is text: correct if both sides are equal after normalize_answer;
    4. gold may also be a list of acceptable answers; matching any one of them counts as correct.
    """
    if isinstance(gold, (list, tuple)):
        return any(is_correct(pred, g, tol) for g in gold)
    if pred is None:
        return False
    text = str(pred)
    has_marker = re.search(r"final\s+answer\s*[:\uff1a]", text, flags=re.I) is not None
    answer = extract_final_answer(text)
    g = _as_number(gold)
    if g is not None:
        nums = _numbers(answer)
        if not nums or (has_marker and len(set(nums)) > 1):
            return False
        p = nums[0] if has_marker else nums[-1]
        t = 1e-6 if tol is None else float(tol)
        return abs(p - g) <= t + 1e-9 * abs(g)
    return normalize_answer(answer) == normalize_answer(gold) and normalize_answer(gold) != ""


def grade(item, answer):
    """Grade an answer with the evaluation item's gold, aliases, and tol: ``grade(item, result["answer"])`` -> bool."""
    golds = [item["gold"]] + list(item.get("aliases", []))
    return is_correct(answer, golds, item.get("tol"))


# ---------------------------------------------------------------------------
# Response objects with the same shape as the Claude SDK's
# ---------------------------------------------------------------------------


class _Obj:
    """A small object with attributes that converts to a dict (field names match the types of the same name in anthropic.types)."""
    _fields = ()

    def __init__(self, **kw):
        for f in self._fields:
            setattr(self, f, kw.get(f))

    def to_dict(self):
        out = {}
        for f in self._fields:
            v = getattr(self, f)
            if isinstance(v, _Obj):
                v = v.to_dict()
            elif isinstance(v, list):
                v = [x.to_dict() if isinstance(x, _Obj) else x for x in v]
            elif isinstance(v, dict):
                v = copy.deepcopy(v)
            out[f] = v
        return out

    model_dump = to_dict

    def __getitem__(self, key):              # allow dict-style access such as block["type"]
        if key in self._fields:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key, default=None):
        return getattr(self, key, default) if key in self._fields else default

    def __repr__(self):
        body = ", ".join(f"{f}={getattr(self, f)!r}" for f in self._fields)
        return f"{type(self).__name__}({body})"

    def __eq__(self, other):
        return isinstance(other, _Obj) and self.to_dict() == other.to_dict()


class TextBlock(_Obj):
    _fields = ("type", "text", "citations")


class ThinkingBlock(_Obj):
    _fields = ("type", "thinking", "signature")


class ToolUseBlock(_Obj):
    _fields = ("type", "id", "name", "input")


class Usage(_Obj):
    _fields = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


class StopDetails(_Obj):
    _fields = ("type", "category", "explanation")


class MockMessage(_Obj):
    """The fields of anthropic.types.Message, with the same names and meanings: id, type, role, model,
    content, stop_reason, stop_sequence, stop_details, usage."""
    _fields = ("id", "type", "role", "model", "content", "stop_reason", "stop_sequence",
               "stop_details", "usage")


_BadRequestBase = _anthropic.BadRequestError if _anthropic is not None else Exception


class MockBadRequestError(_BadRequestBase):
    """MockLLM's simulation of the real API's HTTP 400: the request breaks a rule the real API also enforces.

    When anthropic is installed it is a subclass of ``anthropic.BadRequestError`` (with
    ``status_code``, ``message``, and ``body``; ``body`` has the structure of the API's error
    response), so ``except anthropic.BadRequestError`` works for both the real backend and MockLLM."""
    status_code = 400

    def __init__(self, message):
        body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
        if _anthropic is not None:
            request = _httpx.Request("POST", "https://api.anthropic.com/v1/messages")   # a placeholder, never sent
            super().__init__(message, response=_httpx.Response(400, request=request, json=body), body=body)
        else:                                       # pragma: no cover
            super().__init__(message)
            self.message, self.body = message, body


class MockLLMWarning(UserWarning):
    """A MockLLM reminder: the real API also accepts this (no error), but it isn't recommended; the message explains the real consequence."""


class MockLoopGuardError(RuntimeError):
    """MockLLM was called too many times in one conversation: your agent loop probably has no maximum-step guard."""


def _btype(block):
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)


def _bget(block, key, default=None):
    return block.get(key, default) if isinstance(block, dict) else getattr(block, key, default)


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content or [])


def _text_of(content):
    parts = []
    for b in _blocks(content):
        t = _btype(b)
        if t == "text":
            parts.append(str(_bget(b, "text", "")))
        elif t == "tool_result":
            c = _bget(b, "content", "")
            parts.append(c if isinstance(c, str) else _text_of(c))
    return "\n".join(parts)


def _jsonable(x):
    if isinstance(x, _Obj):
        return x.to_dict()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "model_dump"):
        return x.model_dump()
    return x


def estimate_tokens(obj):
    """Rough token count: characters after JSON serialization / 4 (a common rule of thumb for English text). MockLLM uses it to simulate usage."""
    if obj is None:
        return 0
    s = obj if isinstance(obj, str) else json.dumps(_jsonable(obj), ensure_ascii=False, default=str)
    return math.ceil(len(s) / 4)


def _canon(x):
    """Normalize into a comparable JSON structure: drop fields whose value is None and cache_control markers (they don't change the conversation)."""
    x = _jsonable(x)
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in x.items() if v is not None and k != "cache_control"}
    if isinstance(x, list):
        return [_canon(v) for v in x]
    return x


def print_transcript(messages, width=110):
    """Print an agent conversation (a messages list) as a readable trace: who said what, which tools were
    called, and what they returned.

    A thinking block prints its text (with ``display: "summarized"`` in the request this is a
    reasoning summary, and part of ReAct's Thought); when the text is empty (the default
    ``display: "omitted"``) it says the block is empty."""
    for m in messages:
        role = m["role"] if isinstance(m, dict) else getattr(m, "role", "?")
        content = m["content"] if isinstance(m, dict) else getattr(m, "content", "")
        for b in _blocks(content):
            t = _btype(b)
            if t == "text":
                line = f"[{role}] {_bget(b, 'text', '')}"
            elif t == "thinking":
                thought = str(_bget(b, "thinking", "") or "")
                line = (tr(f"[{role}] (thinking 摘要) {thought}", f"[{role}] (thinking summary) {thought}")
                        if thought else
                        tr(f"[{role}] (thinking 块：文字为空——默认 display=\"omitted\")",
                           f"[{role}] (thinking block: empty text, the default display=\"omitted\")"))
            elif t == "tool_use":
                line = (f"[{role}] → tool_use {_bget(b, 'name')}"
                        f"({json.dumps(_bget(b, 'input'), ensure_ascii=False)})")
            elif t == "tool_result":
                c = _bget(b, "content", "")
                c = c if isinstance(c, str) else _text_of(c)
                flag = " [is_error]" if _bget(b, "is_error", False) else ""
                line = f"[{role}] ← tool_result{flag}: {c}"
            else:
                line = f"[{role}] ({t})"
            line = line.replace("\n", " ⏎ ")
            print(line if len(line) <= width else line[: width - 1] + "…")


# ---------------------------------------------------------------------------
# MockLLM
# ---------------------------------------------------------------------------

FAULT_TYPES = ("early_stop", "wrong_tool", "bad_args", "hallucination", "format_mismatch",
               "loop", "refusal", "truncated")
"""The faults MockLLM can inject. The first five match the five categories of failure analysis; loop
(repeating the same tool call forever), refusal, and truncated (the reply is cut off by max_tokens)
test how a loop handles runs that don't end normally."""


def _fault_category():
    """Fault -> the five failure-analysis categories, named in the current course language."""
    return {
        "wrong_tool": tr("工具选择错误", "wrong tool"),
        "bad_args": tr("参数错误", "bad arguments"),
        "early_stop": tr("提前结束", "early stop"),
        "hallucination": tr("幻觉/编造", "hallucination"),
        "format_mismatch": tr("格式不匹配", "format mismatch"),
    }


def _stop_category():
    """The three faults that end a run abnormally -> categories counted separately in failure triage:
    refusal (stop_reason == "refusal"), truncated (stop_reason == "max_tokens"), and max steps
    (max_steps used up without finishing, e.g. by repeating the same call; the ReAct paper counts
    "unable to recover from repetitive steps" as a reasoning error). They are not part of the five
    categories above."""
    return {
        "refusal": tr("拒答", "refusal"),
        "truncated": tr("截断", "truncated"),
        "loop": tr("超步数", "max steps"),
    }


def __getattr__(name):
    """FAULT_CATEGORY and STOP_CATEGORY are read when used, so they follow set_language() (PEP 562)."""
    if name == "FAULT_CATEGORY":
        return _fault_category()
    if name == "STOP_CATEGORY":
        return _stop_category()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


DEMO_FAULTS = {
    "agent": {"a08": "wrong_tool", "a04": "bad_args", "f02": "early_stop",
              "f01": "hallucination", "a05": "format_mismatch"},
    "workflow": {"f06": "wrong_tool", "a06": "bad_args", "f03": "format_mismatch"},
}
"""The "simulated model that makes mistakes" make_backend() uses by default when there is no key (for the
lecture demo): 8 faults injected in advance, modeled on the ways real models commonly fail. The homework
uses a different fault distribution (make_backend(mock_faults="homework")) that the lecture doesn't show."""

_HOMEWORK_FAULTS = {
    "agent": {"a01": "wrong_tool", "f03": "bad_args", "a06": "early_stop",
              "f06": "hallucination", "a03": "format_mismatch", "a09": "loop"},
    "workflow": {"f05": "wrong_tool", "a10": "bad_args", "f08": "hallucination",
                 "f02": "format_mismatch", "a07": "refusal"},
}
# Homework part D's failure analysis uses this one (different from the lecture's DEMO_FAULTS); the reference labels live only in the dev repo.

_FAULT_PRESETS = {"demo": DEMO_FAULTS, "homework": _HOMEWORK_FAULTS}

_TOOL_OVERHEAD = 286          # with tools, the API injects a tool system prompt of about 286 extra tokens (auto)
_MAX_CALLS_PER_CONVERSATION = 50

def _unknown_reply():
    return tr("（MockLLM）我只认识课程评测集 agents.load_eval() 里的 20 道题，这个问题不在其中，"
              "所以没有剧本可演。想问任意问题，请配置 ANTHROPIC_API_KEY 使用真实的 Claude。\n"
              "(MockLLM only knows the 20 course evaluation questions.)",
              "(MockLLM) I only know the 20 questions in the course evaluation set agents.load_eval(), and this "
              "question isn't one of them, so I have no script to act out. To ask any question you like, set "
              "ANTHROPIC_API_KEY and use the real Claude.")

_REFUSAL_PARTIAL = "Sure, let me start by"     # simulates "refused halfway through": content holds half a sentence

_SAMPLING = ("temperature", "top_p", "top_k")
_THINKING_TYPES = ("thinking", "redacted_thinking")

# Every keyword argument Messages.create() accepts in anthropic SDK 2.3.0 (with another version installed, its signature is added)
_SDK_CREATE_KWARGS = {"model", "max_tokens", "messages", "cache_control", "container", "diagnostics",
                      "inference_geo", "metadata", "output_config", "service_tier", "speed", "stop_sequences",
                      "stream", "system", "thinking", "tool_choice", "tools", "user_profile_id", "workspace_id",
                      "extra_headers", "extra_query", "extra_body", "timeout"}


def _sdk_create_kwargs():
    names = set(_SDK_CREATE_KWARGS)
    if _anthropic is not None:
        try:
            import inspect                                      # noqa: PLC0415
            from anthropic.resources.messages import Messages   # noqa: PLC0415
            names |= {p for p in inspect.signature(Messages.create).parameters if p != "self"}
        except Exception:                                       # noqa: BLE001 -- the mock still works if the SDK internals change
            pass
    return names


_ALLOWED_KWARGS = _sdk_create_kwargs()

_BOUND_API_MSG = (
    "messages.{i}.content.{j}: Invalid `signature` in `thinking` block. "
    "The block is bound to a different conversation. Remove the block, or set "
    "`thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\". That setting requires the "
    "`thinking-binding-controls-2026-08-01` value in the `anthropic-beta` header. ")


def _bound_msg(i, j):
    api = _BOUND_API_MSG.format(i=i, j=j)
    return tr(
        f"400 invalid_request_error（模拟）: {api}"
        "——（MockLLM 模拟 2026-08-31 及以后创建的账号的默认行为）这个 thinking 块之前的内容（system、tools "
        "或更早的某条消息）和它产生时不一样了：在 Opus 5.5 上，历史必须只追加。要清理旧的工具结果或压缩上下文，"
        "请用服务器端的 context editing（clear_tool_uses_20250919）或 compaction，不要在客户端改写已发出的消息。",
        f"400 invalid_request_error (simulated): {api}"
        "-- (MockLLM simulates the default for accounts created on or after 2026-08-31.) What comes before "
        "this thinking block (system, tools, or an earlier message) differs from when the block was produced: "
        "on Opus 5.5, history must be append-only. To clear old tool results or compress the context, use "
        "server-side context editing (clear_tool_uses_20250919) or compaction; don't rewrite messages that "
        "were already sent on the client.")


def _contains(evidence_text, needle):
    """Evidence check: numbers compare by value (tolerance 1e-6), text as a case-insensitive substring."""
    g = _as_number(needle)
    if g is not None:
        return any(abs(x - g) <= 1e-6 * max(1.0, abs(g)) for x in _numbers(evidence_text))
    return str(needle).lower() in str(evidence_text).lower()


def _requirements(item):
    req = list(item.get("evidence", []))
    if item.get("type") == "lookup" and item.get("needs_calculation"):
        req.append(str(item["gold"]))
    return req


def _display_on(kwargs):
    """Whether the request asks for the thinking text (display "summarized"; "updates" is a beta, treated the same here)."""
    think = kwargs.get("thinking")
    return isinstance(think, dict) and think.get("display") in ("summarized", "updates")


def _thought_for(calls):
    """A one-sentence demo reasoning summary, put in the thinking block when display="summarized" (like the real API's summary)."""
    if not calls:
        return "I have what I need, so I will write the final answer now."
    parts = []
    for c in calls:
        arg = next(iter(c.get("input", {}).values()), "")
        parts.append(f"{c['name']} with {arg!r}")
    tail = "; they do not depend on each other, so both go in this turn" if len(calls) > 1 else ""
    return "Next I will call " + " and ".join(parts) + tail + "."


def _one_call_per_step(traj):
    """disable_parallel_tool_use=True: at most one tool call per turn, so parallel calls become consecutive steps."""
    out = []
    for step in traj:
        calls = step.get("tool_calls", [])
        if len(calls) <= 1:
            out.append(step)
            continue
        for n, c in enumerate(calls):
            out.append({"text": step.get("text", "") if n == 0 else "Now the next lookup.", "tool_calls": [c]})
    return out


class MockLLM:
    """A deterministic scripted "model" with the same interface as ``anthropic.Anthropic().messages``: ``create(**kwargs)``.

    The faults argument:
      - None (default): every question follows its reference trajectory (all correct);
      - "demo": use DEMO_FAULTS (the lecture demo's "model that sometimes makes mistakes");
      - "homework": the homework's different fault distribution (not shown in the lecture);
      - a fault name (e.g. "early_stop"): inject that one fault into every question;
      - {qid: fault name}: inject only into these questions (both agent and workflow mode);
      - {"agent": {...}, "workflow": {...}}: specify the two modes separately.

    The read-only attribute ``faults`` is the preset name (None, "demo", "homework", or that fault name);
    with a dict it only shows "custom" -- what was injected stays hidden, and the failure category has to
    be worked out by reading the trace.

    The mode comes from the request: a system prompt containing one of WORKFLOW_PROMPTS -> that workflow
    step; tools -> agent mode; neither -> a single call (answer directly). Request parameters are the same
    as SDK 2.x's messages.create(); with ``tool_choice={"type": "none"}`` no tools are called, with
    ``disable_parallel_tool_use=True`` at most one call per turn, and ``max_tokens=0`` (cache pre-warming)
    returns empty content with stop_reason "max_tokens".
    The attributes ``n_calls``, ``total_input_tokens``, ``total_output_tokens``, and ``log`` record the calls.
    """

    def __init__(self, faults=None):
        self._preset = faults if (faults is None or isinstance(faults, str)) else "custom"
        self._faults = self._parse_faults(faults)
        self._items = {it["id"]: it for it in _eval_raw()["items"]}
        self._bindings = {}      # thinking block signature -> (conversation prefix it was made for, the thinking block before it, text)
        self._warned = set()
        self._cur = {"keys": [None], "last_sig": None}
        self.reset_stats()

    @property
    def faults(self):
        """Preset name: None, "demo", "homework", a fault name, or "custom" (details hidden when set with a dict)."""
        return self._preset

    # ----- configuration -----
    @staticmethod
    def _parse_faults(faults):
        if faults is None:
            return {"agent": {}, "workflow": {}, "all": None}
        if isinstance(faults, str) and faults in _FAULT_PRESETS:
            faults = _FAULT_PRESETS[faults]
        if isinstance(faults, str):
            if faults not in FAULT_TYPES:
                raise ValueError(tr(f"未知的故障 {faults!r}；可选 {FAULT_TYPES} 或预设 {tuple(_FAULT_PRESETS)}",
                                    f"unknown fault {faults!r}; choose from {FAULT_TYPES} or the presets "
                                    f"{tuple(_FAULT_PRESETS)}"))
            return {"agent": {}, "workflow": {}, "all": faults}
        if not isinstance(faults, dict):
            raise ValueError(tr("faults 应是 None、'demo'、'homework'、一个故障名，或 dict",
                                "faults should be None, 'demo', 'homework', a fault name, or a dict"))
        if faults and set(faults) <= {"agent", "workflow"}:
            per = {"agent": dict(faults.get("agent", {})), "workflow": dict(faults.get("workflow", {})),
                   "all": None}
        else:
            per = {"agent": dict(faults), "workflow": dict(faults), "all": None}
        for mode in ("agent", "workflow"):
            for qid, f in per[mode].items():
                if f not in FAULT_TYPES:
                    raise ValueError(tr(f"{qid}: 未知的故障 {f!r}；可选 {FAULT_TYPES}",
                                        f"{qid}: unknown fault {f!r}; choose from {FAULT_TYPES}"))
        return per

    def _fault(self, qid, mode):
        if self._faults["all"]:
            return self._faults["all"]
        return self._faults.get(mode, {}).get(qid)

    def reset_stats(self):
        self.n_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.log = []
        self._ids = 0

    def _warn(self, kind, message):
        """One MockLLM warns about each kind of pattern only once."""
        if kind not in self._warned:
            self._warned.add(kind)
            warnings.warn(message, MockLLMWarning, stacklevel=4)      # points at the line that called create()

    # ----- request validation: the SDK's local TypeError, the API's 400, and patterns the real API accepts but doesn't recommend -----
    def _validate(self, kwargs):
        unknown = set(kwargs) - _ALLOWED_KWARGS
        if unknown:
            raise TypeError(f"Messages.create() got an unexpected keyword argument {sorted(unknown)[0]!r}")
        missing = [p for p in ("max_tokens", "messages", "model") if p not in kwargs]
        if missing:
            raise TypeError("Missing required arguments; Expected ('max_tokens', 'messages' and 'model') "
                            f"arguments to be given (missing: {', '.join(missing)})")
        extra = kwargs.get("extra_body") if isinstance(kwargs.get("extra_body"), dict) else {}
        for p in _SAMPLING:
            if p in kwargs or p in extra:          # can only be sent through extra_body (or an old SDK)
                raise MockBadRequestError(tr(
                    f"400 invalid_request_error（模拟）: `{p}` is not supported on API version 2026-10-21. "
                    f"——新版 API 不再接受采样参数，请删掉 {p}（SDK 2.x 的 create() 也没有这个参数，直接传会在"
                    "本地抛 TypeError）；评测的随机性要靠每题重复多次来处理。",
                    f"400 invalid_request_error (simulated): `{p}` is not supported on API version 2026-10-21. "
                    f"-- The current API no longer accepts sampling parameters; remove {p} (SDK 2.x's create() "
                    "doesn't have this parameter either; passing it directly raises TypeError locally). Handle "
                    "randomness in evaluation by repeating each question several times."))
        if kwargs.get("stream"):
            raise NotImplementedError(tr("MockLLM 不支持流式输出（stream=True）；课程的循环用非流式请求即可。",
                                         "MockLLM doesn't support streaming (stream=True); the course's loops "
                                         "only need non-streaming requests."))
        max_tokens = kwargs["max_tokens"]
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            raise MockBadRequestError(tr("400 invalid_request_error（模拟）: max_tokens 必须是非负整数。",
                                         "400 invalid_request_error (simulated): max_tokens must be a "
                                         "non-negative integer."))
        output_config = kwargs.get("output_config")
        if max_tokens == 0 and isinstance(output_config, dict) and output_config.get("format"):
            raise MockBadRequestError(tr("400 invalid_request_error（模拟）: max_tokens=0（缓存预热）"
                                         "不能与 output_config.format 一起用。",
                                         "400 invalid_request_error (simulated): max_tokens=0 (cache "
                                         "pre-warming) can't be combined with output_config.format."))
        think = kwargs.get("thinking")
        if think is not None:
            ttype = think.get("type") if isinstance(think, dict) else None
            if ttype in ("disabled", "enabled"):
                raise MockBadRequestError(tr(
                    f'400 invalid_request_error（模拟）: "thinking.type.{ttype}" is not supported for this model. '
                    'Use "thinking.type.adaptive" and "output_config.effort" to control thinking behavior. '
                    "——claude-opus-5-5 不能关闭思考，也不接受 budget_tokens；想省钱请用 "
                    "output_config={'effort': 'low'}。",
                    f'400 invalid_request_error (simulated): "thinking.type.{ttype}" is not supported for this '
                    'model. Use "thinking.type.adaptive" and "output_config.effort" to control thinking behavior. '
                    "-- claude-opus-5-5 can't turn thinking off and doesn't accept budget_tokens; to save money, "
                    "use output_config={'effort': 'low'}."))
            if ttype != "adaptive":
                raise MockBadRequestError(tr("400 invalid_request_error（模拟）: thinking 应是 "
                                             "{'type': 'adaptive'}（可加 'display': 'summarized'）。",
                                             "400 invalid_request_error (simulated): thinking should be "
                                             "{'type': 'adaptive'} (optionally with 'display': 'summarized')."))
        tc = kwargs.get("tool_choice")
        if tc is not None:
            ttype = tc.get("type") if isinstance(tc, dict) else None
            if ttype in ("any", "tool"):
                raise MockBadRequestError(tr(
                    '400 invalid_request_error（模拟）: tool_choice: type "tool" and "any" are not supported '
                    "for this model. ——请用默认的 auto，并在提示词里说明该用哪个工具。",
                    '400 invalid_request_error (simulated): tool_choice: type "tool" and "any" are not supported '
                    "for this model. -- Use the default auto, and say in the prompt which tool to use."))
            if ttype not in ("auto", "none"):
                raise MockBadRequestError(tr("400 invalid_request_error（模拟）: tool_choice 应是 "
                                             "{'type': 'auto'} 或 {'type': 'none'}。",
                                             "400 invalid_request_error (simulated): tool_choice should be "
                                             "{'type': 'auto'} or {'type': 'none'}."))
        msgs = kwargs["messages"]
        if not isinstance(msgs, list) or not msgs:
            raise MockBadRequestError(tr("400 invalid_request_error（模拟）: messages 必须是非空列表。",
                                         "400 invalid_request_error (simulated): messages must be a "
                                         "non-empty list."))
        turns, merged = [], set()
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system") or "content" not in m:
                raise MockBadRequestError(tr(
                    f"400 invalid_request_error（模拟）: messages[{i}] 应是 "
                    "{'role': 'user' 或 'assistant', 'content': ...} 形式的 dict。",
                    f"400 invalid_request_error (simulated): messages[{i}] should be a dict of the form "
                    "{'role': 'user' or 'assistant', 'content': ...}."))
            role, blocks = m["role"], _blocks(m["content"])
            if role == "system":                     # a system message mid-conversation (Opus 5.5 supports it): ignored by the script
                if i == 0:
                    raise MockBadRequestError(tr("400 invalid_request_error（模拟）: messages[0] 不能是 system "
                                                 "消息；系统提示请用 system= 参数。",
                                                 "400 invalid_request_error (simulated): messages[0] can't be a "
                                                 "system message; pass the system prompt with system=."))
                continue
            if turns and turns[-1][0] == role:       # like the real API: adjacent same-role messages merge into one turn
                turns[-1][1].extend(blocks)
                merged.add("tool_result" if any(_btype(b) == "tool_result" for b in blocks) else role)
            else:
                turns.append((role, list(blocks)))
        if turns[0][0] != "user":
            raise MockBadRequestError(tr("400 invalid_request_error（模拟）: 第一条消息必须是 user。",
                                         "400 invalid_request_error (simulated): the first message must be "
                                         "from the user."))
        pending, dropped_thinking = None, False
        for role, blocks in turns:
            result_ids = [_bget(b, "tool_use_id") for b in blocks if _btype(b) == "tool_result"]
            if role == "user":
                if pending:
                    missing = [t for t in pending if t not in result_ids]
                    if missing:
                        raise MockBadRequestError(tr(
                            "400 invalid_request_error（模拟）: tool_use ids were found without tool_result "
                            f"blocks immediately after: {', '.join(missing)}. ——上一条 assistant 消息里的"
                            "每个 tool_use 都要在紧随其后的 user 消息里有对应的 tool_result"
                            "（tool_use_id 与 block.id 相同）。",
                            "400 invalid_request_error (simulated): tool_use ids were found without tool_result "
                            f"blocks immediately after: {', '.join(missing)}. -- Every tool_use in the previous "
                            "assistant message needs a matching tool_result in the user message right after it "
                            "(with tool_use_id equal to block.id)."))
                    extra_ids = [t for t in result_ids if t not in pending]
                    if extra_ids:
                        raise MockBadRequestError(tr(
                            "400 invalid_request_error（模拟）: unexpected `tool_use_id` found in "
                            f"`tool_result` blocks: {', '.join(map(str, extra_ids))}.",
                            "400 invalid_request_error (simulated): unexpected `tool_use_id` found in "
                            f"`tool_result` blocks: {', '.join(map(str, extra_ids))}."))
                    if _btype(blocks[0]) != "tool_result":
                        raise MockBadRequestError(tr(
                            "400 invalid_request_error（模拟）: tool_result 块必须排在这条 user 消息的最前面"
                            "（文字只能放在所有 tool_result 之后）。",
                            "400 invalid_request_error (simulated): tool_result blocks must come first in "
                            "this user message (text can only go after all the tool_results)."))
                elif result_ids:
                    raise MockBadRequestError(tr(
                        "400 invalid_request_error（模拟）: 出现了 tool_result，但上一条 assistant 消息里"
                        "没有对应的 tool_use。",
                        "400 invalid_request_error (simulated): there is a tool_result, but the previous "
                        "assistant message has no matching tool_use."))
                pending = None
            else:
                uses = [_bget(b, "id") for b in blocks if _btype(b) == "tool_use"]
                if uses and not any(_btype(b) in _THINKING_TYPES for b in blocks):
                    dropped_thinking = True
                pending = uses or None
        if turns[-1][0] != "user":
            raise MockBadRequestError(tr(
                "400 invalid_request_error（模拟）: This model does not support assistant message prefill. "
                "The conversation must end with a user message.",
                "400 invalid_request_error (simulated): This model does not support assistant message prefill. "
                "The conversation must end with a user message."))
        keys = self._prefix_keys(kwargs)
        last_sig = self._check_bindings(msgs, keys)
        # The request is accepted at this point; warn once about each pattern the real API accepts but doesn't recommend
        if "tool_result" in merged:
            self._warn("split_results", tr(
                       "（MockLLM 提醒）同一轮的 tool_result 被拆成了几条相邻的 user 消息。真实 API 会把相邻的同角色"
                       "消息合并成一轮，不会报错；但拆开发送会让模型以后更少并行调用工具（官方 Parallel tool use 文档）。"
                       "请把同一轮的全部 tool_result 放进同一条 user 消息。",
                       "(MockLLM reminder) One turn's tool_results were split across several adjacent user messages. "
                       "The real API merges adjacent same-role messages into one turn without an error, but sending "
                       "them split makes the model call tools in parallel less often later (official Parallel tool "
                       "use docs). Put all of a turn's tool_results in one user message."))
        elif merged:
            self._warn("same_role", tr(
                       "（MockLLM 提醒）出现了相邻的同角色消息。真实 API 会把它们合并成一轮，不会报错；"
                       "一般不需要这样写。",
                       "(MockLLM reminder) There are adjacent messages with the same role. The real API merges "
                       "them into one turn without an error; usually there's no need to write it this way."))
        if dropped_thinking:
            self._warn("dropped_thinking", tr(
                       "（MockLLM 提醒）有一条带 tool_use 的 assistant 消息里没有 thinking 块。真实 API 接受（不报错），"
                       "但模型会丢掉那一轮的推理。请把 response.content 原样追加为 assistant 消息。",
                       "(MockLLM reminder) An assistant message with a tool_use has no thinking block. The real API "
                       "accepts this (no error), but the model loses that turn's reasoning. Append response.content "
                       "unchanged as the assistant message."))
        return turns, keys, last_sig

    # ----- thinking blocks are bound to their conversation (Opus 5.5's preserved thinking: history is append-only) -----
    @staticmethod
    def _prefix_keys(kwargs):
        """keys[i] = digest of system, tools (sorted by name), and messages[:i]; thinking blocks themselves aren't part of the prefix."""
        system = kwargs.get("system")
        tools = sorted((_canon(t) for t in kwargs.get("tools") or []), key=lambda t: str(t.get("name")))
        head = {"system": _canon(_blocks(system) if system else []), "tools": tools}
        h = hashlib.sha256(json.dumps(head, sort_keys=True, ensure_ascii=False, default=str).encode())
        keys = [h.hexdigest()]
        for m in kwargs["messages"]:
            blocks = [_canon(b) for b in _blocks(m.get("content")) if _btype(b) not in _THINKING_TYPES]
            h.update(b"\x1e" + json.dumps({"role": m.get("role"), "content": blocks}, sort_keys=True,
                                          ensure_ascii=False, default=str).encode())
            keys.append(h.hexdigest())
        return keys

    def _check_bindings(self, messages, keys):
        """For every thinking block sent back (that this MockLLM produced), the conversation before it must be
        exactly what it was when the block was produced; thinking blocks may only be removed from the front,
        not from the middle (each block remembers the one before it). Returns the request's last thinking block."""
        prev = None
        for i, m in enumerate(messages):
            if m.get("role") != "assistant":
                continue
            for j, b in enumerate(_blocks(m.get("content"))):
                if _btype(b) not in _THINKING_TYPES:
                    continue
                sig = _bget(b, "signature")
                rec = self._bindings.get(sig)
                if rec is not None:
                    key, rec_prev, text = rec
                    if (_bget(b, "thinking", "") or "") != text:
                        raise MockBadRequestError(tr(
                            f"400 invalid_request_error（模拟）: messages.{i}.content.{j}: Invalid `signature` in "
                            "`thinking` block. ——thinking 块的内容被改过；请原样回传。",
                            f"400 invalid_request_error (simulated): messages.{i}.content.{j}: Invalid `signature` "
                            "in `thinking` block. -- The thinking block's content was changed; send it back "
                            "unchanged."))
                    if key != keys[i] or (prev is not None and prev != rec_prev):
                        raise MockBadRequestError(_bound_msg(i, j))
                prev = sig
        return prev

    # ----- building responses -----
    def _new_id(self, prefix):
        self._ids += 1
        return f"{prefix}_mock_{self._ids:04d}"

    def _respond(self, kwargs, texts=(), calls=(), *, stop_reason=None, thought="", meta=None,
                 thinking=True, prewarm=False):
        content, sig = [], None
        if thinking and not prewarm:
            sig = self._new_id("sig")
            content.append(ThinkingBlock(type="thinking", thinking=thought if _display_on(kwargs) else "",
                                         signature=sig))
        if not prewarm:
            for t in texts:
                if t:
                    content.append(TextBlock(type="text", text=t, citations=None))
            for c in calls:
                content.append(ToolUseBlock(type="tool_use", id=self._new_id("toolu"), name=c["name"],
                                            input=copy.deepcopy(c["input"])))
        if stop_reason is None:
            stop_reason = "tool_use" if calls else "end_turn"
        details = (StopDetails(type="refusal", category=None,
                               explanation="(MockLLM) Simulated refusal for testing the refusal branch.")
                   if stop_reason == "refusal" else None)
        in_tok = estimate_tokens({"system": kwargs.get("system"), "messages": kwargs["messages"],
                                  "tools": kwargs.get("tools")})
        if kwargs.get("tools"):
            in_tok += _TOOL_OVERHEAD
        out_tok = 0 if prewarm else max(1, estimate_tokens(content))
        resp = MockMessage(id=self._new_id("msg"), type="message", role="assistant",
                           model=kwargs["model"], content=content, stop_reason=stop_reason,
                           stop_sequence=None, stop_details=details,
                           usage=Usage(input_tokens=in_tok, output_tokens=out_tok,
                                       cache_creation_input_tokens=0, cache_read_input_tokens=0))
        if sig is not None:      # remember which conversation this thinking block belongs to (checked when it comes back)
            self._bindings[sig] = (self._cur["keys"][-1], self._cur["last_sig"], content[0].thinking)
        self.n_calls += 1
        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok
        entry = {"stop_reason": stop_reason, "input_tokens": in_tok, "output_tokens": out_tok}
        entry.update(meta or {})
        self.log.append(entry)
        return resp

    def _refuse(self, kwargs, meta):
        """Refusal: HTTP 200, stop_reason "refusal"; content may hold only half a sentence from before the stop (not an answer)."""
        return self._respond(kwargs, texts=[_REFUSAL_PARTIAL], stop_reason="refusal", thinking=False, meta=meta)

    def _truncate(self, kwargs, text, meta):
        """Cut off by max_tokens: stop_reason "max_tokens", the text stops mid-sentence."""
        partial = text[: max(8, len(text) // 2)].rstrip()
        return self._respond(kwargs, texts=[partial], stop_reason="max_tokens",
                             thought="Working out the first step.", meta=meta)

    def _find_item(self, messages):
        first = re.sub(r"\s+", " ", _text_of(messages[0]["content"]))
        for it in self._items.values():
            if re.sub(r"\s+", " ", it["question"]) in first:
                return it
        return None

    @staticmethod
    def _evidence_text(messages, item):
        """All text on the user side of the conversation except the question itself (tool results, workflow notes)."""
        q = re.sub(r"\s+", " ", item["question"])
        parts = []
        for m in messages:
            if m["role"] == "user":
                parts.append(re.sub(r"\s+", " ", _text_of(m["content"])).replace(q, " "))
        return "\n".join(parts)

    @staticmethod
    def _last_result(messages):
        for m in reversed(messages):
            if m["role"] == "user":
                for b in reversed(_blocks(m["content"])):
                    if _btype(b) == "tool_result":
                        c = _bget(b, "content", "")
                        return (c if isinstance(c, str) else _text_of(c)).strip()
        return ""

    def _final_text(self, item, mock, messages, text):
        """The reference trajectory's last step: if the expected evidence isn't in the tool results, guess, as a real model would have to."""
        ev = self._evidence_text(messages, item)
        missing = [r for r in _requirements(item) if not _contains(ev, r)]
        if missing:
            return ("I could not confirm this from the tool results, so this is a guess.\n"
                    f"Final answer: {mock['guess']}"), missing
        return text, []

    # ----- main entry point -----
    def create(self, **kwargs):
        """Same signature as ``client.messages.create(...)`` (keyword arguments only); returns a MockMessage."""
        turns, keys, last_sig = self._validate(kwargs)
        self._cur = {"keys": keys, "last_sig": last_sig}
        messages = kwargs["messages"]
        system = kwargs.get("system") or ""
        if isinstance(system, list):
            system = " ".join(str(_bget(b, "text", "")) for b in system)
        step_name = next((k for k, p in WORKFLOW_PROMPTS.items() if p in system), None)
        mode = "workflow" if step_name else ("agent" if kwargs.get("tools") else "direct")
        if kwargs["max_tokens"] == 0:                      # cache pre-warming: prefill only, no generation
            return self._respond(kwargs, stop_reason="max_tokens", prewarm=True,
                                 meta={"qid": None, "mode": mode, "step": "prewarm"})
        item = self._find_item(messages)
        if item is None:
            return self._respond(kwargs, texts=[_unknown_reply()], meta={"qid": None, "mode": mode})
        mock = item["mock"]
        meta = {"qid": item["id"], "mode": mode}
        if mode == "workflow":
            return self._workflow_step(kwargs, item, mock, step_name, meta)
        if mode == "direct":
            meta["step"] = "direct"
            return self._respond(kwargs, texts=[mock["direct"]], thought="Answering directly, without tools.",
                                 meta=meta)
        return self._agent_step(kwargs, item, mock, meta, sum(1 for role, _ in turns if role == "assistant"))

    def _agent_step(self, kwargs, item, mock, meta, k):
        messages = kwargs["messages"]
        meta["step"] = k
        if k >= _MAX_CALLS_PER_CONVERSATION:
            raise MockLoopGuardError(tr(
                f"同一段对话已经调用了 {k} 次 MockLLM——你的 Agent 循环多半没有最大步数保护（max_steps）。",
                f"MockLLM has been called {k} times in one conversation; your agent loop probably has no "
                "maximum-step guard (max_steps)."))
        fault = self._fault(item["id"], "agent")
        gold = mock["agent"]
        tool_choice = kwargs.get("tool_choice") or {}
        if fault == "refusal":
            return self._refuse(kwargs, meta)
        if tool_choice.get("type") == "none":              # no tools allowed: answer directly without looking anything up
            return self._respond(kwargs, texts=[mock["direct"]],
                                 thought="Tools are turned off for this request, so I answer without them.",
                                 meta=meta)
        if fault == "truncated":
            return self._truncate(kwargs, gold[0].get("text") or "Let me work through this step by step.", meta)
        if fault == "loop":
            first = gold[0]["tool_calls"][0]
            return self._respond(kwargs, texts=["Let me check that again."], calls=[first],
                                 thought=_thought_for([first]), meta=meta)
        if fault == "early_stop":
            traj = [{"text": "I am fairly sure I know this without using any tools.\n"
                             f"Final answer: {mock['guess']}"}]
        elif fault == "wrong_tool":
            if item["type"] == "arithmetic":
                call = {"name": "wiki_search", "input": {"query": " ".join(item["question"].split()[:8])}}
            else:
                call = {"name": "calculator", "input": {"expression": gold[0]["tool_calls"][0]["input"]
                                                        .get("query", item["question"][:40])}}
            traj = [{"text": "Let me use a tool for this.", "tool_calls": [call]},
                    {"text": f"The tool did not settle it, so I will go with my best guess.\n"
                             f"Final answer: {mock['guess']}"}]
        elif fault == "bad_args":
            spec = mock["bad_args"]
            first = "Let me compute this." if spec["call"]["name"] == "calculator" else "Let me look this up."
            traj = [{"text": first, "tool_calls": [spec["call"]]},
                    {"text": spec["final"], "raw": True}]
        elif fault == "hallucination":
            traj = gold[:-1] + [{"text": f"Based on what I found, the answer is {mock['guess']}.\n"
                                         f"Final answer: {mock['guess']}", "raw": True}]
        elif fault == "format_mismatch":
            traj = gold[:-1] + [{"text": mock["format_variant"], "raw": True}]
        else:
            traj = gold
        if tool_choice.get("disable_parallel_tool_use"):
            traj = _one_call_per_step(traj)
        step = traj[min(k, len(traj) - 1)]
        calls = step.get("tool_calls", [])
        if calls:
            return self._respond(kwargs, texts=[step.get("text", "")], calls=calls, thought=_thought_for(calls),
                                 meta=meta)
        text = step["text"]
        if "{last}" in text:
            text = text.replace("{last}", self._last_result(messages))
        if not step.get("raw") and fault is None:
            text, missing = self._final_text(item, mock, messages, text)
            if missing:
                meta["missing_evidence"] = missing
        return self._respond(kwargs, texts=[text], thought=_thought_for(()), meta=meta)

    def _workflow_step(self, kwargs, item, mock, step_name, meta):
        messages = kwargs["messages"]
        wf = mock["workflow"]
        fault = self._fault(item["id"], "workflow")
        meta["step"] = step_name
        thought = f"Following the instructions for the '{step_name}' step."
        if fault == "refusal":
            return self._refuse(kwargs, meta)
        if fault == "truncated":
            return self._truncate(kwargs, "Let me think about what this step needs.", meta)
        lookup = item["type"] == "lookup"
        if step_name == "route":
            route = wf["route"]
            if fault == "wrong_tool":
                route = "ARITHMETIC" if route == "LOOKUP" else "LOOKUP"
            return self._respond(kwargs, texts=[route], thought=thought, meta=meta)
        if step_name == "query":
            if not lookup:
                queries = [" ".join(item["question"].split()[:8])]
            elif fault == "bad_args":
                queries = [mock["bad_args"]["call"]["input"]["query"]]
            else:
                queries = wf["queries"]
            return self._respond(kwargs, texts=["\n".join(queries)], thought=thought, meta=meta)
        if step_name == "expression":
            if fault == "bad_args":
                expr = mock["bad_args"]["call"]["input"]["expression"] if not lookup else "NONE"
            elif fault == "wrong_tool" and lookup:
                expr = "NONE"
            else:
                expr = wf["expression"]
            return self._respond(kwargs, texts=[expr], thought=thought, meta=meta)
        # answer
        if fault == "bad_args" and not lookup:
            expr = mock["bad_args"]["call"]["input"]["expression"]
            text = mock["bad_args"]["final"].replace("{last}", calculator(expr))
        elif fault == "hallucination":
            text = f"According to the notes the answer is {mock['guess']}.\nFinal answer: {mock['guess']}"
        elif fault == "format_mismatch":
            text = mock["format_variant"]
        else:
            text, missing = self._final_text(item, mock, messages, wf["answer"])
            if missing:
                meta["missing_evidence"] = missing
        return self._respond(kwargs, texts=[text], thought=thought, meta=meta)


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def _load_colab_secret():
    """On Colab, read ANTHROPIC_API_KEY from Secrets into the environment (never prints or returns the key)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    try:
        from google.colab import userdata      # noqa: PLC0415 (exists only on Colab)
        key = userdata.get("ANTHROPIC_API_KEY")
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key
    except Exception:                          # noqa: BLE001 -- not on Colab, no such Secret, or no access
        pass


def make_backend(prefer="claude", mock_faults="demo", verbose=True):
    """Return a backend with a ``.create(...)`` method.

    - prefer="claude", ANTHROPIC_API_KEY in the environment (or Colab Secrets), and anthropic installed ->
      the real ``anthropic.Anthropic().messages`` (every call is billed);
    - otherwise (or with prefer="mock", or the environment variable Z2R_LLM_BACKEND=mock) ->
      ``MockLLM(faults=mock_faults)``, by default "demo": a simulated model that follows a script, with
      typical mistakes injected in 8 places (for the lecture demo); the homework uses
      ``mock_faults="homework"`` (a different fault distribution). CI always takes this branch.

    The key is only read from the environment / Colab Secrets; this function never prints or returns it.
    """
    force_mock = prefer == "mock" or os.environ.get("Z2R_LLM_BACKEND", "").lower() == "mock"
    if not force_mock:
        _load_colab_secret()
        if os.environ.get("ANTHROPIC_API_KEY") and importlib.util.find_spec("anthropic") is not None:
            import anthropic                     # noqa: PLC0415
            if verbose:
                print(tr(f"后端：真实 Claude API（模型 {MODEL}）——每次调用都会计费",
                         f"Backend: the real Claude API (model {MODEL}); every call is billed"))
            return anthropic.Anthropic().messages
    if verbose:
        if force_mock:
            why = tr("已指定使用 mock", "mock was requested")
        else:
            why = tr("未检测到 ANTHROPIC_API_KEY", "no ANTHROPIC_API_KEY found")
        extra = {"demo": tr("，模拟一个偶尔犯错的模型（讲义演示用的 agents.DEMO_FAULTS）",
                            ", simulating a model that sometimes makes mistakes with agents.DEMO_FAULTS, "
                            "the lecture demo's faults"),
                 "homework": tr("，模拟一个偶尔犯错的模型（作业用的故障分布，与讲义演示不同）",
                                ", simulating a model that sometimes makes mistakes with the homework's fault "
                                "distribution, which differs from the lecture demo's")}
        extra = extra.get(mock_faults, "") if isinstance(mock_faults, str) else ""
        print(tr(f"后端：MockLLM（{why}{extra}；它的准确率是剧本写的，不代表真实模型）",
                 f"Backend: MockLLM ({why}{extra}; its accuracy is scripted and doesn't represent a real model)"))
    return MockLLM(faults=mock_faults)
