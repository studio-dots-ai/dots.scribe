"""Canonical prompt definitions for dots.scribe."""

from __future__ import annotations

from importlib import resources
from pathlib import Path


def _load_packaged_prompt(filename: str) -> str:
    pkg_file = resources.files("dots_scribe").joinpath("prompts", filename)
    return pkg_file.read_text(encoding="utf-8").rstrip("\n")


DEFAULT_SYSTEM_PROMPT: str = _load_packaged_prompt("system_prompt.txt")
DEFAULT_USER_PROMPT: str = _load_packaged_prompt("user_prompt.txt")


def load_prompts(
    system_prompt: str | Path | None = None,
    user_prompt: str | Path | None = None,
) -> tuple[str, str]:
    """Resolve system and user prompts from explicit text, Path files, or defaults.

    Passing a `Path` reads the prompt from that file; passing a `str` always
    treats it as literal prompt text (never implicitly probing the filesystem).
    """
    sys_text = _resolve_prompt(system_prompt, DEFAULT_SYSTEM_PROMPT)
    usr_text = _resolve_prompt(user_prompt, DEFAULT_USER_PROMPT)
    return sys_text, usr_text


def _resolve_prompt(value: str | Path | None, default: str) -> str:
    if value is None:
        return default
    if isinstance(value, Path):
        return value.read_text(encoding="utf-8").rstrip("\n")
    return value.rstrip("\n")
