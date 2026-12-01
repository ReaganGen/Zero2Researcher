"""zero2researcher: course toolkit for 'Zero2Researcher: From Zero Programming to Beginning AI Researcher'.

Students import data loaders and check functions from here. Anything the course
asks students to implement themselves is deliberately NOT provided in this package.

The course comes in Chinese and English. Every notebook's import cell calls
set_language("zh") or set_language("en"); the toolkit's messages (check results,
hints, agent prompts) follow it. Without that call the language comes from the
environment variable Z2R_LANG, and is Chinese if that is unset.
"""
import os

__version__ = "0.1.0"

LANGUAGES = ("zh", "en")
_lang = os.environ.get("Z2R_LANG", "zh")


def set_language(lang: str) -> None:
    """Choose the language of the toolkit's messages: "zh" (Chinese) or "en" (English)."""
    global _lang
    if lang not in LANGUAGES:
        raise ValueError(f"language must be one of {LANGUAGES}, got {lang!r}")
    _lang = lang


def get_language() -> str:
    return _lang


def tr(zh, en):
    """Return the Chinese or the English version of a message, whichever language is set.

    Call it when the message is shown, not at import time: a module-level
    tr(...) would freeze the language that was set when the module was imported.
    """
    return en if _lang == "en" else zh
