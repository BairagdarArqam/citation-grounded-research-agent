"""Prompt templates live in .txt files next to this module, one per purpose.

Keeping prompts out of Python code means they can be diffed, versioned and compared on
their own (Phase 5 records which prompt versions produced which results).

Templates use ``string.Template`` placeholders (``$name``), not ``str.format`` braces,
so prompts can contain literal JSON ``{ ... }`` without escaping.
"""

from functools import cache
from importlib.resources import files
from string import Template


@cache
def load_prompt(name: str) -> str:
    """Return the raw text of ``prompts/<name>.txt``."""
    return files(__package__).joinpath(f"{name}.txt").read_text(encoding="utf-8")


def render_prompt(name: str, **values: str) -> str:
    """Fill the template's ``$placeholders``. A missing value raises KeyError."""
    return Template(load_prompt(name)).substitute(values)
