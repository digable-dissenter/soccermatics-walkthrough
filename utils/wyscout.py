import re

_DOUBLE_ESCAPED_UNICODE = re.compile(r"\\u([0-9a-fA-F]{4})")


def fix_name(name: str) -> str:
    """Repair Wyscout player names that were double-escaped when players.json was generated.

    Roughly a fifth of players.json's shortName values store literal backslash-u-XXXX
    text (e.g. "F\\u00e0bregas") instead of the real accented character ("Fàbregas"),
    because the escape sequence was written out twice during export. json.load() can't
    fix this on its own since the string is already valid, un-escaped text by the time
    it reaches Python — the fix has to happen after loading.
    """
    if not isinstance(name, str) or "\\u" not in name:
        return name
    return _DOUBLE_ESCAPED_UNICODE.sub(lambda m: chr(int(m.group(1), 16)), name)
