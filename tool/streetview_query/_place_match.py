"""Use provider names and addresses to justify a street-view lookup point."""

from __future__ import annotations

import re
import unicodedata
from typing import Any


_ADMIN_LEVELS = {
    "continent", "country", "country region", "state", "province", "region", "county", "municipality",
    "city", "city district", "district", "borough", "suburb", "town", "village", "hamlet", "neighbourhood",
    "国家", "省", "市", "城市", "区县", "乡镇", "村庄",
}
_HAN = re.compile(r"[\u3400-\u9fff]")
_SEPARATORS = re.compile(r"[,，;；、\n]+")
_GENERIC = {"station", "railway station", "train station", "bus stop", "park", "museum", "airport", "bridge",
            "火车站", "车站", "公交站", "公园", "博物馆", "机场", "大桥"}
_LOCALITY_ENDINGS = ("省", "市", "县", "区", "镇", "乡", "村", "街道")
_ADMIN_PREFIX = re.compile(r"([\u3400-\u9fff]{1,20}?)(特别行政区|自治区|自治州|自治县|省|市|地区|盟|区|县|旗|镇|乡|街道)")
_ADMIN_RANK = {
    "省": 1, "自治区": 1, "特别行政区": 1,
    "市": 2, "地区": 2, "盟": 2, "自治州": 2,
    "区": 3, "县": 3, "旗": 3, "自治县": 3, "镇": 4, "乡": 4, "街道": 4,
}
_ADDRESS_LEVELS = {"address", "building", "house", "road", "street", "house number", "道路", "门牌号", "门址", "兴趣点"}


def _text(value: str) -> str:
    # Fold Latin accents, preserving significant marks in other scripts.
    chars = []
    latin = False
    for char in unicodedata.normalize("NFD", unicodedata.normalize("NFKC", value).casefold()):
        if unicodedata.category(char).startswith("M"):
            if not latin:
                chars.append(char)
        else:
            latin = "LATIN" in unicodedata.name(char, "")
            chars.append(char if char.isalnum() else " ")
    return " ".join(unicodedata.normalize("NFC", "".join(chars)).split())


def _parts(value: str) -> list[str]:
    return [part for item in _SEPARATORS.split(value) if (part := _text(item))]


def _name_strings(row: dict):
    for key in ("name", "displayName", "aliases", "namedetails"):
        values = row.get(key)
        if key == "displayName" and isinstance(values, dict):
            values = values.get("text")
        elif key == "namedetails" and isinstance(values, dict):
            values = [v for k, v in values.items() if k.split(":")[0] in
                      {"name", "alt_name", "official_name", "short_name", "int_name", "loc_name"}]
        elif isinstance(values, dict):
            values = list(values.values()) if key == "aliases" else None
        if isinstance(values, str):
            values = (values,)
        if isinstance(values, (list, tuple)):
            yield from (item for item in values if isinstance(item, str))
    yield from (v for k, v in row.items() if k.startswith("name:") and isinstance(v, str))


def _address(row: dict) -> str:
    return next((row[k].strip() for k in ("formatted_address", "formattedAddress", "display_name", "address")
                 if isinstance(row.get(k), str) and row[k].strip()), "")


def matched_place_label(query: str, row: dict) -> str:
    """Keep the provider's original spelling and the address that identified the place."""
    if isinstance(row.get("matched_name"), str) and row["matched_name"].strip():
        return row["matched_name"].strip()
    terms = _parts(query)
    names = list(_name_strings(row))
    if terms:
        for value in names:
            for label in _SEPARATORS.split(value):
                if _text(label) == terms[0]:
                    return label.strip()
    # Geocoders such as AMap may use the district for 'name' on an address match.
    return _address(row) or next((v.strip() for v in names if v.strip()), "")


def _matches_chinese_locality(query: str, component: str) -> bool:
    from tool.geocode._mainland_text import _admin_names

    country_match = False
    for country in ("中华人民共和国", "中国大陆", "中国"):
        if component.startswith(country):
            country_match = query == country
            component = component[len(country):]
            break
    offset = rank = 0
    known_names, _ = _admin_names()
    while match := _ADMIN_PREFIX.match(component, offset):
        suffix = match[2]
        if _ADMIN_RANK[suffix] <= rank:
            break
        rank = _ADMIN_RANK[suffix]
        offset = match.end()
        if country_match and match[0] in known_names:
            return True
        if query in (match[0], component[:offset]):
            return True
        if query == match[1]:
            # A known city such as 南京 cannot be confirmed by an unrelated
            # township such as 南京镇. Use the existing mainland name index.
            return query not in known_names or match[0] in known_names
        if suffix in ("自治区", "自治州") and match[1].startswith(query):
            # Some formal names include an ethnic designation, e.g. 广西壮族自治区.
            if query in known_names and match[0] in known_names:
                return True
    return False


def _has_qualifier(query: str, evidence: set[str]) -> bool:
    if query in evidence:
        return True
    if _HAN.search(query):
        return any(_matches_chinese_locality(query, item) for item in evidence)
    # Some geocoders include a numeric postal code in the locality component.
    return any(re.sub(r"^\d+[ -]+|[ -]+\d+$", "", item) == query for item in evidence)


def _matches(subject: str, qualifiers: list[str], row: dict) -> bool:
    names = {name for value in _name_strings(row) for name in _parts(value)}
    address = _parts(_address(row))
    # A landmark containing the name of a city provides no evidence it is in that city.
    evidence = set(address)
    if address and (address[0] == subject or address[0] in names):
        evidence = set(address[1:])
    if isinstance(row.get("country_code"), str):
        evidence.add(_text(row["country_code"]))
    if not all(_has_qualifier(qualifier, evidence) for qualifier in qualifiers):
        return False
    first = address[0] if address else ""
    level = _text(str(row.get("match_level") or row.get("primaryType") or row.get("type") or ""))
    administrative = level in _ADMIN_LEVELS or level.startswith("administrative area")
    if administrative:
        # A city name appearing later in the formatted address is only context.
        labels = names or {first}
        return subject in labels or any(
            _HAN.search(label) and label.endswith(_LOCALITY_ENDINGS) and
            (label[:-1] == subject or (subject == first and subject.endswith(label)))
            for label in labels
        )
    if subject in names:
        return True
    for name in names - _GENERIC:
        if subject.startswith(name + " ") and subject[len(name) + 1:] in address:
            return True
        if subject.endswith(" " + name) and subject[:-len(name) - 1] in address:
            return True
    address_entity = (not names or level in _ADDRESS_LEVELS or
                      all(name.endswith(_LOCALITY_ENDINGS) for name in names))
    if address_entity and subject == first:
        return True
    if address_entity and first.isdecimal() and len(address) > 1 and subject == first + " " + address[1]:
        return True
    if _HAN.search(subject):
        # AMap can return a district as the name of a precise street address.
        # Only trim a recognisable locality prefix, not an arbitrary name prefix.
        for part in address:
            if address_entity and part.endswith(subject) and part[:-len(subject)].endswith(_LOCALITY_ENDINGS):
                return True
        for name in names:
            if len(name) > 1 and name not in _GENERIC and subject.endswith(name):
                locality = subject[:-len(name)]
                if len(locality) > 1 and _has_qualifier(locality, set(address)):
                    return True
    return False


def select_place(query: str, rows: Any) -> tuple[dict | None, str]:
    """Require an identifiable entity and reject distinct sites matching equally well."""
    from tool.streetview_query._streetview import _haversine_m, _point_from_mapping

    if not rows:
        return None, "no_result"
    terms = _parts(query)
    if not terms or terms[0] in _GENERIC:
        return None, "insufficient_match"
    matches = []
    for row in rows:
        if isinstance(row, dict) and _matches(terms[0], terms[1:], row):
            point = _point_from_mapping(row)
            if point is not None:
                # Allow different entrances/pins at the same site within 100 metres.
                if any(_haversine_m(point, previous) > 100 for _, previous in matches):
                    return None, "ambiguous_place"
                matches.append((row, point))
    return (matches[0][0], "matched") if matches else (None, "insufficient_match")
