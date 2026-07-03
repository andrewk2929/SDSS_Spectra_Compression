"""
Maps raw SDSS SUBCLASS strings to a base spectral type (letter + subtype digit,
e.g. 'F9', 'K5', 'G2' -- matching the granularity used in the project spec's own
examples) and flags entries that should be excluded from the main OBAFGKM
comparison, with an explicit, auditable reason for each exclusion. Nothing is
silently dropped: every excluded row is returned with a reason string so it can
be logged.
"""

import re

_CROSSMATCH_ID = re.compile(r"\s*\([^)]*\)\s*$")
_BASE_TYPE = re.compile(r"^(?:sd:?)?([OBAFGKM])(\d(?:\.\d)?)?")


def classify_subclass(raw_subclass: str):
    """
    Returns (base_type, excluded_reason).
    Exactly one of the two is None: base_type is set when the star belongs in
    the main OBAFGKM analysis; excluded_reason explains why it doesn't.
    """
    s = _CROSSMATCH_ID.sub("", raw_subclass).strip()

    if "/" in s:
        return None, "ambiguous between two best-fit templates, SDSS did not resolve to a single subtype"

    if s == "OB":
        return None, "ambiguous between two best-fit templates, SDSS did not resolve to a single subtype"

    m = _BASE_TYPE.match(s)
    if not m:
        return None, f"non-stellar or exotic physical class ({s}); spectral structure not comparable to OBAFGKM stars"

    letter, digit = m.group(1), m.group(2)
    if not digit:
        return None, f"no resolved spectral subtype digit (classification only to letter precision: {s})"

    return letter + digit, None
