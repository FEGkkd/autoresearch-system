"""Deterministic, offline element extractor.

It never invents text: every element is a span of the paper's own title/abstract/full text, and
its evidence is the sentence that contains it (exact offsets)."""

from __future__ import annotations

import re

from rae.core.text import STOPWORDS, candidate_phrases, canonical_key, singularize, split_sentences
from rae.extract.lexicon import (
    BLOCKED_KEYS,
    CONTROL_METHOD_MODIFIERS,
    GENERIC,
    HEADS,
    NAMED_TYPES,
    NON_ML_LOSS,
    SIM_MARKERS,
    adjective_like,
    is_generic,
    named_type,
)
from rae.extract.schema import ExtractedElement, PaperText

CUES: dict[str, re.Pattern[str]] = {
    "method": re.compile(
        r"\b(we|this (paper|work|letter|article))\s+(propose|present|introduce|develop|design|formulate|"
        r"describe|build|devise|leverage)|\bour (method|approach|framework|model|system|policy|algorithm)\b|"
        r"\bis proposed\b|\b(called|named|dubbed)\b", re.I),
    "problem": re.compile(
        r"\b(problem of|challenge|challenging|remains? (an )?(open|difficult|unsolved)|difficult|struggle|"
        r"limitation|bottleneck|address(es|ing)?|tackl(e|es|ing)|suffer|fail to|hinder|however)\b", re.I),
    "dataset": re.compile(r"\b(dataset|benchmark|simulator|evaluated on|experiments on|tested on|suite)\b", re.I),
    "conclusion": re.compile(
        r"\b(results? (show|demonstrate|indicate|suggest|reveal)|we (show|find|found|demonstrate|observe)|"
        r"outperform\w*|improv\w+|achiev\w+|significantly|reduc\w+|increas\w+|surpass\w*|"
        r"fails? to|degrad\w+|does not|do not|no significant)\b", re.I),
    "theory": re.compile(r"\b(theorem|prove|proof|theoretical|guarantee|bound|convergence|lyapunov)\b", re.I),
}
NEG = re.compile(r"\b(fails? to|failed to|degrad\w+|worse|does not|do not|did not|no significant|hurts?|"
                 r"cannot|unable|decreas\w+ (the )?(success|accuracy|performance))\b", re.I)
POS = re.compile(r"\b(outperform\w*|improv\w+|achiev\w+|surpass\w*|increas\w+|boost\w*|enabl\w+|"
                 r"better|higher|state-of-the-art|robust(ly)?)\b", re.I)
NAME = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[A-Za-z0-9\-]*[A-Za-z0-9])\b")
ACRONYM_DEF = re.compile(r"((?:[A-Za-z][A-Za-z\-]*\s+){1,7})\(([A-Z][A-Za-z0-9\-]{1,10}?)s?\)")
NAME_STOP = {"DoF", "DOF", "RGB", "RGB-D", "GPU", "GPUs", "CPU", "API", "SOTA", "AI", "ML", "IMU", "DEMO", "USA",
             "EU", "PhD", "CNN", "RNN", "MLP", "LLM", "LLMs", "VLM", "VLMs", "II", "III", "IV", "TL", "DR"}
TAG = re.compile(r"^\s*\[[^\]]{1,20}\]\s*")  # leading tags such as "[DEMO]" or "[Re]"
TYPE_PRIORITY = ("dataset", "theory", "variable", "method", "problem", "object")


def find_acronyms(text: str) -> dict[str, str]:
    """'reinforcement learning (RL)' -> {'RL': 'reinforcement learning'} when initials match."""
    out: dict[str, str] = {}
    for m in ACRONYM_DEF.finditer(text):
        acr = m.group(2)
        letters = [c.lower() for c in acr if c.isalpha() and c.isupper()] or [acr[0].lower()]
        words = re.findall(r"[A-Za-z][A-Za-z\-]*", m.group(1))
        initials: list[str] = []
        for w in words:
            initials.extend(p[0].lower() for p in w.split("-") if p)
        for k in range(1, len(words) + 1):
            cand = words[-k:]
            ini = []
            for w in cand:
                ini.extend(p[0].lower() for p in w.split("-") if p)
            if ini == letters or [w[0].lower() for w in cand] == letters:
                if cand[0].lower() not in STOPWORDS:
                    out[acr] = " ".join(cand)
                break
    return out


def head_type(phrase: str, sentence_types: set[str]) -> str | None:
    toks = [singularize(t) for t in re.findall(r"[a-z0-9\-]+", phrase.lower())]
    if not toks:
        return None
    head = toks[-1]
    head_raw = phrase.lower().split()[-1]
    matches = [t for t in TYPE_PRIORITY if head in HEADS[t] or head_raw in HEADS[t]]
    if head == "loss" and len(toks) > 1 and toks[-2] in NON_ML_LOSS:
        matches = [t for t in matches if t != "method"]
    if head == "control" and set(toks[:-1]) & CONTROL_METHOD_MODIFIERS:
        return "method"
    if not matches:
        # modifiers can identify objects, e.g. "dexterous hand" head=hand handled above; "humanoid" alone
        return None
    for t in matches:
        if t in sentence_types:
            return t
    return matches[0]


def _tail_only_adjective(phrase: str, key: str) -> bool:
    """True when the phrase is <adjectives> + a generic tail word: the key that is left after the tail is
    stripped names no thing ("contact-rich tasks" -> "contact rich")."""
    from rae.core.text import GENERIC_TAILS, singularize

    words = re.findall(r"[a-z0-9]+", phrase.lower())
    if not words or singularize(words[-1]) not in GENERIC_TAILS:
        return False
    toks = key.split()
    return bool(toks) and adjective_like(toks[-1])


class RuleExtractor:
    name = "rule"
    version = "1.7"

    def __init__(self, max_fulltext_chars: int = 20000) -> None:
        self.max_fulltext_chars = max_fulltext_chars

    def _sentence_types(self, sent: str) -> set[str]:
        return {t for t, rx in CUES.items() if rx.search(sent)}

    def extract(self, paper: PaperText) -> list[ExtractedElement]:
        fields = paper.fields()
        if "fulltext" in fields:
            fields["fulltext"] = fields["fulltext"][: self.max_fulltext_chars]
        acronyms: dict[str, str] = {}
        for txt in fields.values():
            acronyms.update(find_acronyms(txt))
        out: list[ExtractedElement] = []
        seen: set[tuple[str, str]] = set()

        def add(el: ExtractedElement) -> None:
            key = (el.type, el.canonical_hint or canonical_key(el.text) if el.type != "conclusion" else el.evidence)
            if key in seen:
                return
            seen.add(key)
            out.append(el)

        lower_words = set(re.findall(r"\b[a-z][a-z\-]+\b", " ".join(fields.values())))

        def shouted(nm: str) -> bool:
            """An all-caps word that the same paper also writes in lower case is emphasis, not a name."""
            w = nm.lower()
            return w in lower_words or (w.endswith("s") and w[:-1] in lower_words) or (
                fields["title"].isupper() and len(nm) > 4)

        tag = TAG.match(fields["title"])
        ts = tag.end() if tag else 0  # skip leading tags such as "[DEMO]" (offsets stay exact)
        for fname, text in fields.items():
            sents = [(ts, len(text), text[ts:])] if fname == "title" else split_sentences(text)
            for s_start, s_end, sent in sents:
                stypes = self._sentence_types(sent)
                if fname == "title":
                    stypes.add("method")
                base_conf = 0.6 if fname == "title" else 0.5
                # 1) typed noun phrases by head noun
                for _ps, _pe, ph in candidate_phrases(sent):
                    key = canonical_key(ph)
                    if not key or key in GENERIC or key in BLOCKED_KEYS or len(key) < 3 or is_generic(key.split()):
                        continue
                    if _tail_only_adjective(ph, key):
                        continue  # "dexterous tasks" -> "dexterous", "hierarchical approach" -> "hierarchical"
                    t = head_type(ph, stypes)
                    fixed, nt = named_type(key)
                    if fixed and (t == "method" or nt is None or key in NAMED_TYPES):
                        t = nt  # "PDMS actuator" stays an object; "SoftHand", "FEM", "IoT" are not methods
                    if t is None:
                        continue
                    if t == "dataset" and key.split()[-1] in ("environment", "environments") and not (
                            set(key.split()) & SIM_MARKERS):
                        continue  # "unstructured environments" is a setting, not a dataset
                    if len(key.split()) == 1 and t in ("problem", "variable", "object") and key in GENERIC:
                        continue
                    conf = base_conf + (0.2 if t in stypes else 0.0)
                    add(ExtractedElement(t, ph, sent, fname, s_start, s_end, min(conf, 0.9),
                                         canonical_hint=None))
                # 2) named methods / acronyms in method-cue sentences
                if "method" in stypes or fname == "title":
                    for m in NAME.finditer(sent):
                        nm = m.group(0)
                        if nm.lower() in NAMED_TYPES:
                            hint, t = (canonical_key(acronyms[nm]) if nm in acronyms else None), NAMED_TYPES[nm.lower()]
                        elif nm in acronyms:
                            hint = canonical_key(acronyms[nm])
                            fixed, nt = named_type(hint)
                            t = nt if fixed else (head_type(acronyms[nm], stypes) or "method")
                        else:
                            hint, t = None, "method"
                        if len(nm) < 2 or nm.lower() in GENERIC or nm in NAME_STOP or t is None:
                            continue
                        if is_generic(canonical_key(nm).split()):
                            continue  # "GPU-Accelerated"
                        if nm.isupper() and nm not in acronyms and shouted(nm):
                            continue  # "DEXTERITY", "MOTOR": an emphasised English word, not a name
                        add(ExtractedElement(t, nm, sent, fname, s_start, s_end, base_conf + 0.1, canonical_hint=hint))
                elif any(m.group(0) in acronyms for m in NAME.finditer(sent)):
                    for m in NAME.finditer(sent):
                        nm = m.group(0)
                        if nm in acronyms:
                            fixed, nt = named_type(canonical_key(acronyms[nm]))
                            t = nt if fixed else head_type(acronyms[nm], stypes)
                            if t:
                                add(ExtractedElement(t, nm, sent, fname, s_start, s_end, base_conf,
                                                     canonical_hint=canonical_key(acronyms[nm])))
                # 3) conclusions with polarity
                if fname != "title" and "conclusion" in stypes:
                    pol = -1 if NEG.search(sent) else (1 if POS.search(sent) else 0)
                    add(ExtractedElement("conclusion", sent[:300], sent, fname, s_start, s_end, 0.5, polarity=pol))
        return [e for e in out if e.verify(paper)]
