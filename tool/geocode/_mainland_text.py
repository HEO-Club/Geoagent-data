"""Recognize mainland administrative names when a forward lookup has no coordinates."""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


_COUNTRY = {"中国", "中国大陆", "中华人民共和国", "china", "mainland china", "people's republic of china"}
_SEPARATE_COVERAGE = re.compile(r"香港|澳[门門]|[台臺][湾灣]|\b(?:hong\s*kong|maca[ou]|taiwan)\b")


@lru_cache(maxsize=1)
def _admin_names() -> tuple[tuple[str, ...], set[str]]:
    path = Path(__file__).with_name("mainland_admin_names.json")
    rows = json.loads(path.read_text(encoding="utf-8"))["names"]
    chinese = tuple({name for full, short, _ in rows for name in (full, short)})
    romanized = {pinyin for _, _, pinyin in rows}
    return chinese, romanized


def has_mainland_locality(text: str) -> bool:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    parts = [part.strip() for part in re.split(r"[,;、\n]+", text) if part.strip()]
    if not parts:
        return False
    # Country and city qualifiers usually follow a comma in international addresses.
    locality = parts[-1]
    if len(parts) > 1 and locality.isdecimal():
        parts.pop()
        locality = parts[-1]
    if locality in _COUNTRY:
        return len(parts) == 1 or not _SEPARATE_COVERAGE.search(parts[-2])
    if parts[0] in _COUNTRY:
        return not _SEPARATE_COVERAGE.search(parts[1])
    if locality.startswith(("中华人民共和国", "中国大陆", "中国")):
        return not _SEPARATE_COVERAGE.search(locality)
    chinese, romanized = _admin_names()
    if locality.startswith(chinese):
        return True
    # Match whole pinyin words, including spellings such as Xī'ān / Xi'an.
    folded = unicodedata.normalize("NFKD", locality.replace("'", ""))
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    words = re.findall(r"[^\W_]+", folded)
    return bool(words) and (words[0] in romanized or words[-1] in romanized)
