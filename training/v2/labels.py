"""Rule-made Helm labels: explanation level, worked steps, and the format mode of every reply token.

All functions are pure. The 0.7 five-head turn labels and Pick tags come from training.seventh (re-exported here so
the SFT builder has one place to import every label from).
"""
import re

from franok.echo import HELM_EXTRA_CLASSES, MODE_CLASSES, NO_LABEL
from training.seventh import labels as seventh
from training.seventh.data import named, tags

LEVELS = HELM_EXTRA_CLASSES["level"]
REASONING = HELM_EXTRA_CLASSES["reasoning"]
MODES = MODE_CLASSES
MODE_INDEX = {name: i for i, name in enumerate(MODES)}
NONE = NO_LABEL

__all__ = ["HARD_KINDS", "hard_negative_kind", "LEVELS", "REASONING", "MODES", "MODE_INDEX", "NONE", "level", "reasoning", "mode_spans", "char_modes", "token_modes",
           "reply_mode_labels", "seventh", "named", "tags"]


def _fold(text, lang):
    """Lowercase without the Turkish dotted/dotless i trap (str.lower turns I into i, and İ into i + a combining dot)."""
    if lang == "tr":
        text = text.replace("I", "ı").replace("İ", "i")
    else:
        text = text.replace("İ", "i")
    return text.lower()


def _any(patterns):
    return re.compile("|".join(f"(?:{p})" for p in patterns))


# Written the same way in a Turkish message, so matched on plain-lowercased text whatever the language.
_SHARED_SIMPLE = _any((r"\beli5\b", r"\blike i['’]?m (?:5|five)\b"))
_SHARED_TECHNICAL = _any((r"\brigorous(?:ly)?\b", r"\bformal (?:proof|definition)\b"))
_SIMPLE = {
    "en": _any((r"\bin (?:plain|simple|layman['’]?s) (?:terms|words|english|language)\b",
                r"\bsimple (?:explanation|words|terms|language|way)\b", r"\bkeep it simple\b",
                r"\bfor (?:a |an )?(?:child|kid|kids|children|beginner|beginners|novice|layperson)\b",
                r"\b(?:5|five)[- ]year[- ]old\b", r"\bnon[- ]?technical\b", r"\bdumb(?:ed)? (?:it )?down\b")),
    "tr": _any((r"\bbas[iı]t[çc]e\b", r"\bbasit (?:bir )?(?:dille|terimlerle|şekilde|sekilde|anlat\w*|kelimelerle)\b",
                r"\bsade\b", r"\bsadeleştir\w*",
                r"\bçocu[kğ]\w*\s+(?:anlat\w*|için|gibi)\b", r"\bçocuğa anlatır gibi\b",
                r"\b(?:5|beş) yaş[ıi]nda\w*\b", r"\bbeş yaş\b",
                r"\b(?:yeni başlayan\w*|acemi\w*|başlangıç seviye\w*)\b", r"\bherkesin anlayabileceği\b")),
}
_TECHNICAL = {
    "en": _any((r"\btechnical(?:ly)?\b(?!\s+(?:support|issue|issues|problem|problems|difficulties|debt))",
                r"\bin[- ]depth\b", r"\bdeep dive\b", r"\badvanced\b(?!\s+search)",
                r"\bprecise(?:ly)?\b(?!\s+(?:what|how|why|when|where|who))", r"\bgraduate[- ]level\b",
                r"\bformal(?:ly)?\s+(?:proof|definition|treatment|derivation|explanation|description|specification|"
                r"semantics|logic|notation|verification|argument|statement)\b")),
    "tr": _any((r"\bteknik\w*", r"\bayr[iı]nt[iı]l[iı]\w*", r"\bderinlemesine\b", r"\bileri (?:düzey|seviye)\w*",
                r"\btitiz\w*", r"\bkesin (?:bir )?(?:dille|şekilde|sekilde|tanım\w*)",
                r"\bmatematiksel (?:olarak|bir şekilde)\b", r"\bresmi (?:bir )?(?:ispat|tanım|dille)\w*")),
}


def level(user_text, lang):
    """simple when the message asks for plain wording, technical when it asks for rigor, else standard.

    A message that asks for both is contradictory and counts as standard."""
    if lang not in _SIMPLE:
        raise ValueError(f"language must be en or tr, not {lang!r}")
    plain, folded = user_text.replace("İ", "i").lower(), _fold(user_text, lang)
    simple = bool(_SHARED_SIMPLE.search(plain) or _SIMPLE[lang].search(folded))
    technical = bool(_SHARED_TECHNICAL.search(plain) or _TECHNICAL[lang].search(folded))
    if simple == technical:
        return "standard"
    return "simple" if simple else "technical"


_STEP_MARK = re.compile(r"^[ \t]*(?:step|adım|adim)[ \t]*\d+\b", re.I | re.M)
_NUMBERED = re.compile(r"^[ \t]*\d{1,2}[.)][ \t]+(\S.*)$", re.M)
_ARITHMETIC = re.compile(r"\d\s*[+*×÷^/]\s*[\d(]|\d\s+-\s+\d")
_VARIABLE_EQUALS = re.compile(r"\b[a-zA-Z]\s*=|=\s*[a-zA-Z]\b")
_MATH_TOKEN = re.compile(r"\\[a-zA-Z]+|\b(?:sin|cos|tan|cot|log|ln|exp|sqrt|lim|max|min|sum|det|gcd|lcm|mod)\b")
_EQUATION_CHARS = re.compile(r"[\s\w+\-*/^=()\[\]{}.,<>≤≥≠≈±×÷√∑∫π%|!:$\\]+")
_RELATION = re.compile(r"=|≤|≥|≠|≈|<|>")
_LONG_WORD = re.compile(r"[^\W\d_]{3,}")


def is_equation_line(line):
    """A line made only of symbols, digits, short variables and known function names, with a relation sign."""
    line = line.strip()
    if len(line) < 3 or not _RELATION.search(line):
        return False
    bare = _MATH_TOKEN.sub(" ", line)
    return bool(_EQUATION_CHARS.fullmatch(bare)) and not _LONG_WORD.search(bare)


def has_arithmetic(line):
    """The line carries an equation or arithmetic: an '=' beside digits or a variable, or digits joined by an operator."""
    if "=" in line and (re.search(r"\d", line) or _VARIABLE_EQUALS.search(line)):
        return True
    return bool(_ARITHMETIC.search(line))


def reasoning(reply):
    """stepwise when the reply shows worked steps, direct otherwise.

    Worked steps are two "Step n"/"Adım n" lines, two numbered lines that themselves hold arithmetic or an equation,
    or three lines (outside code fences) that hold arithmetic or an equation. A numbered list of items is direct."""
    if len(_STEP_MARK.findall(reply)) >= 2:
        return "stepwise"
    if sum(has_arithmetic(m[1]) for m in _NUMBERED.finditer(reply)) >= 2:
        return "stepwise"
    fenced, math_lines = False, 0
    for line in reply.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        elif not fenced and has_arithmetic(line):
            math_lines += 1
    return "stepwise" if math_lines >= 3 else "direct"


_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_LIST_LINE = re.compile(r"^[ \t]*(?:[-*][ \t]+\S|\d{1,3}[.)][ \t]+\S)")
# $ opens before a non-space and closes after a non-space that is not followed by a digit, so "$5 and $10" is prose.
_INLINE_MATH = re.compile(r"(?<![\\$\w])\$(?![\s$])[^$\n]+?(?<![\s\\])\$(?![\w$])|\\\([^\n]+?\\\)")
_DISPLAY_OPEN = {"$$": "$$", "\\[": "\\]"}


def char_modes(text):
    """Mode index of every character. Precedence: code, then math, then list, then prose."""
    marks = [MODE_INDEX["prose"]] * len(text)

    def paint(start, end, mode):
        marks[start:end] = [MODE_INDEX[mode]] * (end - start)

    lines, pos = [], 0
    for line in text.splitlines(keepends=True):
        lines.append((pos, pos + len(line), line))
        pos += len(line)
    fence = display = None  # open code fence marker, open display-math closer
    for start, end, raw in lines:
        body = raw.rstrip("\r\n")
        if fence is not None:
            paint(start, end, "code")
            closing = _FENCE.match(body)
            if closing and closing[1][0] == fence[0] and len(closing[1]) >= len(fence) and not closing[2].strip():
                fence = None
            continue
        opening = _FENCE.match(body)
        if opening and not (opening[1][0] == "`" and "`" in opening[2]):
            fence = opening[1]
            paint(start, end, "code")
            continue
        stripped = body.strip()
        if display is not None:
            paint(start, end, "math")
            if display in body:
                display = None
            continue
        opener = next((o for o in _DISPLAY_OPEN if stripped.startswith(o)), None)
        if opener:
            paint(start, end, "math")
            closer = _DISPLAY_OPEN[opener]
            if closer not in stripped[len(opener):]:
                display = closer
            continue
        if is_equation_line(body):
            paint(start, end, "math")
            continue
        if _LIST_LINE.match(body):
            paint(start, end, "list")
        for m in _INLINE_MATH.finditer(body):
            paint(start + m.start(), start + m.end(), "math")
    return marks


def mode_spans(text):
    """Cover text with contiguous (start, end, mode) spans in character offsets."""
    marks = char_modes(text)
    spans, first = [], 0
    for i in range(1, len(text) + 1):
        if i == len(text) or marks[i] != marks[first]:
            spans.append((first, i, MODES[marks[first]]))
            first = i
    return spans


def token_modes(text, offsets):
    """Mode index of each token: the mode at its first non-space character (its first character if all are space)."""
    marks, out = char_modes(text), []
    for start, end in offsets:
        piece = text[start:end]
        at = start + len(piece) - len(piece.lstrip())
        out.append(marks[at if at < end else start])
    return out


def reply_mode_labels(text, offsets):
    """Mode labels at the n+1 positions ASSISTANT, r_0 .. r_(n-1) of a reply of n tokens.

    The label at position t is the mode of token t+1: ASSISTANT gets the mode of r_0, r_0 that of r_1, and so on.
    r_(n-1) gets NONE because the token after it is END, which has no mode."""
    modes = token_modes(text, offsets)
    return [*modes, NONE]


# Requests a tool-calling model confuses with a maker or the calculator but that the language model answers itself.
HARD_KINDS = ("algebra", "creative", "base_conversion")
_EQUATION = r"\b\d*[a-z]\s*[+\-]\s*\d+\s*=\s*\d+"
_HARD = {
    "base_conversion": {
        "en": _any((r"\d[^\n]{0,40}\b(?:binary|hexadecimal|hex|octal)\b", r"\b(?:binary|hexadecimal|hex|octal)\b[^\n]{0,40}\d",
                    r"\b(?:convert|change|translate|write|express)\b[^\n]{0,30}\b(?:binary|hexadecimal|hex|octal)\b",
                    r"\b(?:in|to|into|from) base[- ]?\d{1,2}\b", r"\bbase[- ]?(?:2|8|16)\b", r"\d_\{?\d{1,2}\}?(?!\d)")),
        "tr": _any((r"\d[^\n]{0,40}\b(?:ikilik|ikili|onaltılık|onaltılı|sekizlik|sekizli|binary|hex)\w*",
                    r"\b(?:ikilik|ikili|onaltılık|onaltılı|sekizlik|sekizli|binary|hex)\w*[^\n]{0,40}\d",
                    r"\btaban\w*[^\n]{0,40}\d", r"\d[^\n]{0,40}\btaban\w*", r"\d_\{?\d{1,2}\}?(?!\d)")),
    },
    "creative": {
        "en": _any((r"\b(?:write|compose|create|draft|make|give me)\b[^.?!\n]{0,40}\b(?:poem|poetry|haiku|limerick|sonnet|verse|couplet|rhyme|lyrics|story)\b",)),
        "tr": _any((r"\b(?:şiir|dörtlük|haiku|hikaye|hikâye|öykü|şarkı sözü|mani)\w*[^\n]{0,40}\b(?:yaz|oluştur|bestele|ver|anlat)\w*",
                    r"\b(?:yaz|oluştur|bestele|ver|anlat)\w*[^\n]{0,40}\b(?:şiir|dörtlük|haiku|hikaye|hikâye|öykü|şarkı sözü|mani)\w*")),
    },
    "algebra": {
        "en": _any((r"\b(?:solve|find|what is|simplify|factor|expand)\b[^\n]{0,30}\b[a-z]\b[^\n]{0,20}[=^]", _EQUATION, r"\bsolve for [a-z]\b",
                    r"\b(?:derivative|differentiate|integral|integrate|antiderivative)\b", r"\bd/dx\b", r"\bf\s*['′]\s*\(",
                    r"\blimit\b[^\n]{0,40}\bapproaches\b", r"\blim\b")),
        "tr": _any((_EQUATION, r"\b[a-z]\s*kaçtır\b", r"\bdenklem\w*\s+çöz", r"\b(?:türev|integral)\w*", r"\bf\s*['′]\s*\(")),
    },
}


MAX_REQUEST_CHARS = 400  # a longer message is a document with a request in it, not a request


def hard_negative_kind(user_text, lang):
    """The hard-negative kind of a short request (base_conversion, creative or algebra), or None."""
    if lang not in _SIMPLE:
        raise ValueError(f"language must be en or tr, not {lang!r}")
    if len(user_text) > MAX_REQUEST_CHARS:
        return None
    text = _fold(user_text.replace("$", " "), lang)
    return next((kind for kind in ("base_conversion", "creative", "algebra") if _HARD[kind][lang].search(text)), None)
