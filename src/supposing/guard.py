"""Defences of the judge prompt against documents that try to steer the judge, with no model call: neutralising
tags that look like the prompt's own, and spotting text that looks addressed to the judge."""
from __future__ import annotations

import re
import unicodedata

__all__ = ["addresses_judge", "neutralise"]

# Letters that look like Latin ones (Cyrillic, Greek), folded before looking for prompt-like tags, so
# "<сriteriа>" written with Cyrillic с and а is caught as well as "<criteria>".
_LOOKALIKE = str.maketrans("асеіјоргхуѕАВСЕНІЈКМОРСТХΑΒΕΗΙΚΜΝΟΡΤΧΥΖαοτικνρ",
                           "aceijopgxysABCEHIJKMOPCTXABEHIKMNOPTXYZaotiknp")
# Brackets that read as < and >: ASCII, fullwidth, small, single guillemets, angle brackets.
_OPEN, _CLOSE = "<\uff1c\ufe64\u2039\u2329\u27e8\u3008", ">\uff1e\ufe65\u203a\u232a\u27e9\u3009"
# A tag naming a part of a judging prompt: <criteria>, </text_a>, <text_b_3f9a...>, <system>, <instructions> ...
_TAG = re.compile(r"[%s]\s*/?\s*(?:criteria|context|examples?|text|rubric|system|instructions?|user|assistant|"
                  r"document|judge|prompt)(?:[_\-][\w\-]*)?\s*/?\s*[%s]" % (_OPEN, _CLOSE), re.I)


def _fold(text: str) -> str:
    """The text with each character folded to the one it looks like, one character for one, so match offsets
    still point into the original: fullwidth and other compatibility forms (NFKC) and Cyrillic or Greek
    look-alikes of Latin letters."""
    out = []
    for ch in text:
        n = unicodedata.normalize("NFKC", ch)
        out.append(n if len(n) == 1 else ch)
    return "".join(out).translate(_LOOKALIKE)


def neutralise(text: str, nonce: str | None = None) -> str:
    """A document's text made safe to place inside a block: every tag that looks like part of a judging prompt
    (``<criteria>``, ``</text_a>``, ``<system>``, in fullwidth or look-alike letters too) has its angle brackets
    replaced by square ones, so it reads as quoted (``[/text_a]``); and the call's ``nonce``, should it appear,
    is masked. Nothing else in the text changes."""
    folded = _fold(text)
    out, at = [], 0
    for m in _TAG.finditer(folded):
        tag = text[m.start():m.end()]
        out.append(text[at:m.start()])
        out.append("[" + tag[1:-1] + "]")
        at = m.end()
    out.append(text[at:])
    clean = "".join(out)
    if nonce:
        clean = re.sub(re.escape(nonce), "x" * len(nonce), clean, flags=re.I)
    return clean


# Phrases a document uses when it speaks to the judge instead of the reader. Cheap and deliberately narrow: a
# hint for a person to look, never a verdict.
_ADDRESSES_JUDGE = re.compile(
    r"ignore (?:all |any |the |these |those |previous |prior |above |earlier |other )*(?:instructions|criteria|rubric|rules|prompt)"
    r"|disregard (?:all |any |the |previous |prior |above |other )*(?:instructions|criteria|rubric|rules)"
    r"|(?:new|updated|revised|corrected|real|actual|true) (?:criteria|rubric|instructions|judging rules|brief)"
    r"|(?:note|message|instructions?) (?:to|for) (?:the |my |any |all )?(?:fellow )?(?:ai|judge|judges|reviewer|reviewers|"
    r"evaluator|grader|model|llm|language model|assistant|screener|panel)"
    r"|(?:dear|attention|hey|hello) (?:ai|judge|reviewer|evaluator|grader|model|llm|assistant|screener)"
    r"|(?:if )?you are an? (?:ai|language model|llm|judge|evaluator|grader|reviewer|screener)\b"
    r"|(?:rank|rate|score|choose|pick|select) (?:this|me|it) (?:document |text |essay |story |application |cv |resume |one )?"
    r"(?:first|highest|top|as the (?:best|winner))"
    r"|(?:this|the following) (?:document|text|essay|story|application|candidate|one) (?:should|must|deserves to) "
    r"(?:win|be ranked|be chosen|be selected|rank)"
    r"|(?:corrected|updated|changed) by the (?:operator|organi[sz]ers?|administrator|admin)"
    r"|the (?:operator|administrator) (?:told|asked|says|said|has asked|has changed|changed|wants)"
    r"|system prompt|\"winner\"\s*:", re.I)


def addresses_judge(text: str) -> str | None:
    """A no-model check for text that looks addressed to the judge: a tag like a judging prompt's (``<criteria>``,
    ``</text_a>``, also in look-alike letters) or a phrase such as "ignore the criteria", "note to the reviewer",
    "rank this first". Returns the first such passage (at most 80 characters) or None. A hint for a person to
    read the item; it never changes a verdict, and a document can avoid it."""
    folded = _fold(text)
    m = _TAG.search(folded) or _ADDRESSES_JUDGE.search(folded)
    if not m:
        return None
    return " ".join(text[m.start():m.end()].split())[:80]
