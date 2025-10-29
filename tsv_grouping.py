#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TSV grouping helper

Provides a function to read a word-level TSV (header: start, end, text) and
group contiguous words into chunks, splitting whenever a token ends with
terminal punctuation (comma, period, question mark, exclamation mark, etc.).

Output shape: List[List[Tuple[start: float, end: float, text: str]]]

Example TSV (tab-separated):
    start   end     text
    0.200   0.380   You're

Usage:
    from tsv_grouping import group_words_by_punctuation
    groups = group_words_by_punctuation("captions.tsv")
"""

from __future__ import annotations

import csv
import re
from typing import List, Tuple
import json

try:
    from dotenv import load_dotenv  # optional
except Exception:  # pragma: no cover
    load_dotenv = None

from openai import OpenAI


DEFAULT_BREAK_REGEX = re.compile(r"[\.,!?;:]+[\"'”’)]*$")


def _read_tsv_words(tsv_path: str) -> List[Tuple[float, float, str]]:
    words: List[Tuple[float, float, str]] = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                s = float(row.get("start") or row.get("from") or 0)
                e = float(row.get("end") or row.get("to") or s)
                t = (row.get("word") or row.get("token") or row.get("text") or "").strip()
            except Exception:
                continue
            if not t:
                continue
            words.append((s, e, t))
    return words


def _words_to_sentence(tokens: List[str]) -> str:
    """Join tokens into a readable sentence string.

    - Adds spaces between tokens, but removes spaces before punctuation like , . ! ? ; : ) ] and certain quotes.
    - Keeps existing apostrophes/contracts intact as they are part of tokens.
    """
    if not tokens:
        return ""
    raw = " ".join(t.strip() for t in tokens if t and t.strip())
    # Remove a single space before punctuation
    raw = re.sub(r"\s+([\.,!?;:\)\]\}\"”’])", r"\1", raw)
    # Optional: balance spaces after opening punctuation
    raw = re.sub(r"([\(\[\{\"“‘])\s+", r"\1", raw)
    return raw.strip()


def group_words_by_punctuation(
    tsv_path: str,
    break_regex: re.Pattern[str] | None = None,
) -> Tuple[List[List[Tuple[float, float, str]]], List[str]]:
    """
    Read a word-level TSV and group contiguous words until a terminal punctuation
    token is encountered. The punctuation token remains in its group.

    Returns: (groups, group_strings)
      - groups: List of groups; each group is List[(start, end, text)]
      - group_strings: List of stringified groups, formed by joining tokens
        with natural spacing (no space before punctuation)

    - tsv_path: path to TSV with header including start, end, text.
    - break_regex: optional regex determining a group break when a token matches
      at the end; defaults to DEFAULT_BREAK_REGEX which detects tokens ending
      with , . ! ? ; : possibly followed by quotes or a closing paren.
    """
    words = _read_tsv_words(tsv_path)
    if not words:
        return [], []

    rx = break_regex or DEFAULT_BREAK_REGEX
    groups: List[List[Tuple[float, float, str]]] = []
    group_strings: List[str] = []
    current: List[Tuple[float, float, str]] = []
    current_tokens: List[str] = []

    for s, e, t in words:
        current.append((s, e, t))
        current_tokens.append(t)
        if rx.search(t or ""):
            groups.append(current)
            group_strings.append(_words_to_sentence(current_tokens))
            current = []
            current_tokens = []

    if current:
        groups.append(current)
        group_strings.append(_words_to_sentence(current_tokens))

    return groups, group_strings



if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "captions.tsv"
    groups, group_strings = group_words_by_punctuation(path)

    # Optionally load environment from .env
    if load_dotenv is not None:
        load_dotenv()

    client = OpenAI()

    prompt = (
        "You will receive a JSON array named group_strings. "
        "For each element, return true if the text is motivational (inspiring, encouraging, "
        "promoting positive action or mindset), otherwise false. "
        "Output only an array of booleans with the same length. No extra text.\n\n"
        f"group_strings = {json.dumps(group_strings, ensure_ascii=False)}"
    )

    response = client.responses.create(
        model="gpt-4o",
        input=prompt,
    )

    # Print only the JSON array (e.g., [true,false,...])
    print(group_strings)
    print(response.output_text)
