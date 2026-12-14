"""LLM-backed extractor. The model proposes elements + verbatim quotes; we keep only elements whose quote
is found *exactly* in the paper text (otherwise rejected and counted)."""

from __future__ import annotations

from rae.extract.schema import ELEMENT_TYPES, ExtractedElement, PaperText
from rae.llm.client import LLMClient

SYSTEM = (
    "You extract structured research elements from scientific papers. Use ONLY the given text. "
    "For each element, copy an evidence quote VERBATIM (character-for-character) from the text; never "
    "paraphrase, never add knowledge from outside the text. If unsure, omit the element."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "elements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(ELEMENT_TYPES)},
                    "name": {"type": "string"},
                    "evidence_quote": {"type": "string"},
                    "polarity": {"type": "integer", "enum": [-1, 0, 1]},
                },
                "required": ["type", "name", "evidence_quote", "polarity"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["elements"],
    "additionalProperties": False,
}
GUIDE = """Element types:
- object: the physical/abstract research object or platform (e.g. a robot hand, deformable objects)
- problem: the task or open problem addressed
- method: the technique proposed or used
- theory: theoretical tools / guarantees
- variable: measured quantities / metrics
- dataset: datasets, benchmarks, simulators
- conclusion: a reported finding (name = short paraphrase is NOT allowed; use the quote), polarity +1 if the
  finding is an improvement/positive effect, -1 if negative/failure, 0 otherwise.
Keep names short (1-6 words) and copied from the text."""


class LLMExtractor:
    name = "llm"

    def __init__(self, client: LLMClient | None = None, max_chars: int = 12000) -> None:
        self.client = client or LLMClient()
        self.max_chars = max_chars
        self.version = f"1.0-{self.client.provider.model}"[:32]
        self.rejected_by_paper: dict[int, int] = {}

    def extract(self, paper: PaperText) -> list[ExtractedElement]:
        fields = paper.fields()
        body = f"TITLE: {fields['title']}\n\nABSTRACT: {fields.get('abstract', '')}"
        if "fulltext" in fields:
            body += f"\n\nFULL TEXT (truncated): {fields['fulltext'][: self.max_chars]}"
        data = self.client.complete_json("extract", SYSTEM, GUIDE + "\n\n" + body, SCHEMA)
        out: list[ExtractedElement] = []
        rejected = 0
        for it in data.get("elements", []):
            quote = (it.get("evidence_quote") or "").strip()
            if not quote:
                rejected += 1
                continue
            for fname, txt in fields.items():
                idx = txt.find(quote)
                if idx >= 0:
                    el = ExtractedElement(
                        type=it["type"], text=(it.get("name") or "").strip()[:300] or quote[:300],
                        evidence=quote, field=fname, char_start=idx, char_end=idx + len(quote),
                        confidence=0.75, polarity=int(it.get("polarity") or 0),
                    )
                    if el.verify(paper):
                        out.append(el)
                    else:
                        rejected += 1
                    break
            else:
                rejected += 1  # quote not found verbatim -> possible hallucination, dropped
        self.rejected_by_paper[paper.paper_id] = rejected
        return out
