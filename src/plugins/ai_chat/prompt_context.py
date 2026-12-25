"""Quote external evidence without changing the prefix of unchanged history."""
from __future__ import annotations

import hashlib
import hmac
import html
import re
import secrets


_BOUNDARY_KEY = secrets.token_bytes(32)


def escaped_evidence_size(content: str) -> int:
    return len(html.escape(content, quote=False))


_OMITTED = "\n...[中间省略 {} 字符]...\n"
_OMITTED_MARK = re.compile(r"\n\.\.\.\[中间省略 (\d+) 字符\]\.\.\.\n")


def truncate_head_tail(text: str, max_chars: int, *, entity_safe: bool = False) -> str:
    """Keep about 40% head and 60% tail; shell errors and results sit at the end.

    A result is cut once when recorded and again on the wire. An earlier mark
    the new cut touches is folded into it, so the count stays the total.
    """
    if len(text) <= max_chars:
        return text
    earlier = [(m.start(), m.end(), int(m[1])) for m in _OMITTED_MARK.finditer(text)]
    # Size the mark for the largest count it can carry, so one pass fits.
    room = max_chars - len(_OMITTED.format(len(text) + sum(count for *_, count in earlier)))
    if room <= 0:
        return _OMITTED.format(len(text))[:max(max_chars, 0)]
    head = room * 2 // 5
    tail = len(text) - (room - head)
    spans = [(start, end) for start, end, _ in earlier]
    if entity_safe:
        spans += [m.span() for m in re.finditer(r"&[^;]*;", text)]
    for start, end in spans:
        if start < head < end:
            head = start
        if start < tail < end:
            tail = end
    omitted = tail - head + sum(count - (end - start) for start, end, count in earlier if head <= start and end <= tail)
    return text[:head] + _OMITTED.format(omitted) + text[tail:]


def quote_evidence(content: str, kind: str, *, stable: bool = False, max_chars: int | None = None) -> str:
    # A process-random key keeps identical history blocks cacheable without
    # retaining chat text in a second cache. Escaping, not secrecy, closes tags.
    nonce = (
        hmac.new(_BOUNDARY_KEY, (kind + "\0" + content).encode(), hashlib.sha256).hexdigest()[:32]
        if stable else secrets.token_hex(16)
    )
    opening = f'<untrusted kind="{html.escape(kind, quote=True)}" id="{nonce}">\n'
    closing = f'\n</untrusted id="{nonce}">'
    escaped = html.escape(content, quote=False)
    if max_chars is not None:
        available = max_chars - len(opening) - len(closing)
        if available < 0:
            return "[evidence omitted]"[:max(max_chars, 0)]
        if len(escaped) > available:
            escaped = truncate_head_tail(escaped, available, entity_safe=True)
    return opening + escaped + closing


_QUOTED = re.compile(r'<untrusted kind="[^"]*" id="([0-9a-f]{32})">\n(.*)\n</untrusted id="\1">', re.DOTALL)


def unquote_evidence(text: str) -> str:
    """The text inside a quote_evidence wrapper, so it can be quoted again as part of something larger."""
    quoted = _QUOTED.match(text)
    return html.unescape(quoted[2]) if quoted is not None else text
