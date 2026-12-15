"""Deterministic text utilities: normalisation, sentence splitting, SimHash, phrase candidates."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Iterator

STOPWORDS = frozenset(
    """a an the and or of for to in on at by with from into via over under between among within without
    is are was were be been being this that these those it its we our us they their them which who whom
    whose what when where why how as than then also such can could may might will would shall should do
    does did done not no nor but if while both either neither each every all any some more most less least
    very much many few new novel propose proposed present presents presented paper approach method methods
    work study show shows shown demonstrate demonstrates results result using use used based towards toward
    via et al i e g ie eg one two three first second third further however thus therefore here there
    across about up down out off only own same so too just over again once since until because during before
    after above below through upon whether among against per etc four five six seven eight nine ten eleven
    twelve dozen dozens hundred hundreds""".split()
)

_VERB_STEMS = """improve increase reduce decrease achieve outperform enable show demonstrate require learn train
evaluate propose present remain lead allow provide yield introduce develop design leverage exploit combine
generate produce predict enhance surpass exceed boost fail degrade struggle suffer address tackle solve
consider study investigate explore apply obtain compute estimate perform make take enable support capture
transfer adapt generalize scale operate deploy run reach attain match lack need suggest indicate reveal
observe find prove derive validate verify extend integrate employ adopt rely bridge mitigate
alleviate garner attract gain receive draw use utilize""".split()
VERBS = frozenset(
    {v for st in _VERB_STEMS for v in (st, st + "s", st + "d", st + "ed", st + "es", st + "ing",
                                         (st[:-1] + "ing") if st.endswith("e") else st + "ing")}
    | {"is", "are", "was", "were", "has", "have", "had", "can", "achieves", "found", "shown", "made", "taken",
       "led", "run", "ran", "built", "trained", "learned", "learnt", "outperforms"}
)
NOUN_GERUNDS = frozenset("""learning training planning modeling modelling sampling matching grasping tracking
mapping reasoning pretraining scaling computing transferring generating""".split())
PHRASE_BREAK = (STOPWORDS | VERBS) - NOUN_GERUNDS

_ws = re.compile(r"\s+")
_nonword = re.compile(r"[^a-z0-9\- ]+")
_sent_split = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def normalize_ws(s: str) -> str:
    return _ws.sub(" ", s or "").strip()


def normalize_title(title: str) -> str:
    """Aggressive normalisation for duplicate detection."""
    t = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode()
    t = t.lower()
    t = re.sub(r"\$[^$]*\$", " ", t)  # strip inline LaTeX
    t = _nonword.sub(" ", t.replace("-", " "))
    return _ws.sub(" ", t).strip()[:500]


def tokenize(s: str) -> list[str]:
    return [w for w in _nonword.sub(" ", (s or "").lower().replace("-", " ")).split() if w]


def content_tokens(s: str) -> list[str]:
    return [w for w in tokenize(s) if w not in STOPWORDS and len(w) > 1 and not w.isdigit()]


def singularize(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("sses", "shes", "ches", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "os")):
        return w[:-1]
    return w


ADJ_TO_NOUN = {"robotic": "robot", "robotics": "robot", "multifingered": "multi fingered",
               "multifinger": "multi finger",
               # closed compounds written both ways ("finetuning" / "fine-tuning")
               "finetuning": "fine tuning", "finetune": "fine tune", "finetuned": "fine tuned",
               "pretraining": "pre training", "pretrain": "pre train", "pretrained": "pre trained",
               "teleoperated": "teleoperation", "sim2real": "sim to real"}

LEADING_MODIFIERS = frozenset("""real novel new various different several existing standard typical challenging
complex diverse general generic proposed simple efficient effective robust accurate prior previous current
recent modern conventional traditional classical popular common unknown unseen given specific
physical""".split())


# Trailing words that only say "this is a kind of method/problem": "machine learning techniques" and
# "assembly tasks" denote the same concept as "machine learning" and "assembly".
GENERIC_TAILS = frozenset("""technique method approach algorithm framework paradigm scheme strategy task problem
pipeline methodology""".split())


def normalized_tokens(text: str) -> list[str]:
    """Token stream on which concept keys are defined (ascii, lower case, singular, no stopwords but "of").
    Every canonical key is a contiguous run of the normalised tokens of its phrase, so a key can be looked
    up in the normalised tokens of a whole abstract."""
    out: list[str] = []
    for t in tokenize(unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()):
        for u in ADJ_TO_NOUN.get(t, t).split():
            u = singularize(u)
            if u not in STOPWORDS or u == "of":
                out.append(u)
    return out


def canonical_key(phrase: str) -> str:
    """Canonical concept key: lowercase, ascii, singularised content words (order kept), without leading
    modifiers ("novel", "complex") or generic tails ("techniques", "tasks")."""
    toks = normalized_tokens(phrase)
    while toks and (toks[0] in STOPWORDS or (toks[0] in LEADING_MODIFIERS and len(toks) > 1)):
        toks.pop(0)
    while toks and toks[-1] in STOPWORDS:
        toks.pop()
    while len(toks) > 1 and toks[-1] in GENERIC_TAILS:
        toks.pop()
        while toks and toks[-1] in STOPWORDS:
            toks.pop()
    return " ".join(toks)[:250]


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, sentence) spans over the ORIGINAL text so evidence offsets are exact."""
    out: list[tuple[int, int, str]] = []
    if not text:
        return out
    pos = 0
    for m in _sent_split.finditer(text):
        seg = text[pos : m.start()]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            out.append((pos + lead, m.start(), seg.strip()))
        pos = m.end()
    seg = text[pos:]
    if seg.strip():
        lead = len(seg) - len(seg.lstrip())
        out.append((pos + lead, pos + lead + len(seg.strip()), seg.strip()))
    return out


def _h64(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")


def simhash(text: str, ngram: int = 2) -> int:
    """64-bit SimHash over word n-grams. Returned as signed int64 so it fits a BIGINT column."""
    toks = content_tokens(text)
    feats: Iterable[str] = (
        [" ".join(toks[i : i + ngram]) for i in range(max(1, len(toks) - ngram + 1))] if toks else []
    )
    v = [0] * 64
    n = 0
    for f in feats:
        n += 1
        h = _h64(f)
        for i in range(64):
            v[i] += 1 if (h >> i) & 1 else -1
    if n == 0:
        return 0
    x = 0
    for i in range(64):
        if v[i] > 0:
            x |= 1 << i
    return x - (1 << 64) if x >= (1 << 63) else x


def hamming(a: int, b: int) -> int:
    return bin((a ^ b) & ((1 << 64) - 1)).count("1")


def stable_hash(*parts: object, n: int = 16) -> str:
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()
    return h[:n]


_phrase_break = re.compile(r"[,;:()\[\]{}\"“”]|(?<!\w)-(?!\w)|\s(?:and|or|but|while|which|that|whereas)\s", re.I)


_LY_KEEP = frozenset("assembly family anomaly supply butterfly poly monopoly reply italy jelly belly".split())
CLAUSE_WORDS = frozenset("""whereas whilst although though despite unlike ensure ensures ensuring encode encodes encoding
manipulate manipulates manipulating offer offers offering controlling allowing aims aim aiming thereby hence
providing remains toward towards via""".split())


def _keep_in_phrase(word: str) -> bool:
    w = word.lower()
    if w in PHRASE_BREAK or w in CLAUSE_WORDS:
        return False
    if not any(c.isalpha() for c in w):  # pure numbers / percentages break phrases
        return False
    if len(w) > 4 and w.endswith("ly") and w not in _LY_KEEP:  # adverbs ("stably", "fully")
        return False
    return True


def candidate_phrases(sentence: str, max_words: int = 5) -> Iterator[tuple[int, int, str]]:
    """RAKE-style candidate keyphrases with exact offsets inside ``sentence``."""
    for chunk_m in re.finditer(r"[^,;:()\[\]{}\"]+", sentence):
        chunk = chunk_m.group(0)
        base = chunk_m.start()
        words = list(re.finditer(r"[A-Za-z0-9][A-Za-z0-9\-]*", chunk))
        run: list[re.Match[str]] = []
        for w in words + [None]:  # type: ignore[list-item]
            if w is not None and _keep_in_phrase(w.group(0)):
                run.append(w)
                continue
            if run:
                for i in range(0, len(run), max_words):
                    part = run[i : i + max_words]
                    s, e = part[0].start(), part[-1].end()
                    yield base + s, base + e, chunk[s:e]
                run = []
