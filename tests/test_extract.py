import json

from sqlalchemy import select

from rae.core.text import canonical_key
from rae.db.models import Element, Paper, PaperExtraction
from rae.extract.llm_extractor import LLMExtractor
from rae.extract.rule_extractor import RuleExtractor, find_acronyms
from rae.extract.schema import ExtractedElement, PaperText
from rae.extract.service import run_extraction
from rae.ingest.service import IngestStats, get_or_create_domain, upsert_paper
from rae.llm.client import LLMClient
from rae.llm.providers import LLMResult

ABS = ("Dexterous manipulation of deformable objects remains challenging due to the sim-to-real gap. "
       "We propose DexDiff, a diffusion policy trained with reinforcement learning (RL) and domain randomization. "
       "We evaluate on the YCB benchmark and a real Allegro hand. Results show that DexDiff improves success "
       "rate by 20%. We prove a convergence guarantee for the policy update.")
P = PaperText(1, "[DEMO] Diffusion Policy for Dexterous In-Hand Manipulation", ABS)


def test_rule_extractor_evidence_is_verbatim():
    els = RuleExtractor().extract(P)
    assert els
    for e in els:
        src = P.fields()[e.field]
        assert src[e.char_start : e.char_end] == e.evidence
        if e.type != "conclusion":
            assert e.text.lower() in e.evidence.lower()
    got = {(e.type, e.text.lower()) for e in els}
    for exp in [("method", "diffusion policy"), ("problem", "sim-to-real gap"), ("dataset", "ycb benchmark"),
                ("variable", "success rate"), ("theory", "convergence guarantee"), ("method", "domain randomization"),
                ("method", "reinforcement learning")]:
        assert exp in got, exp
    assert not any(e.text == "DEMO" for e in els)  # leading tags are ignored
    concl = [e for e in els if e.type == "conclusion"]
    assert concl and concl[0].polarity == 1


def test_acronyms():
    assert find_acronyms("trained with reinforcement learning (RL) and model predictive control (MPC)") == {
        "RL": "reinforcement learning", "MPC": "model predictive control"}


def test_verify_rejects_tampered_evidence():
    e = ExtractedElement("method", "diffusion policy", "a diffusion policy", "abstract", 0, 18)
    assert not e.verify(P)


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, payload):
        self.payload = payload
        self.n = 0

    def complete_json(self, system, prompt, schema, max_tokens):
        self.n += 1
        return LLMResult(json.dumps(self.payload), 1000, 200, self.model)


def test_llm_extractor_drops_hallucinated_quotes():
    payload = {"elements": [
        {"type": "method", "name": "DexDiff", "evidence_quote": "We propose DexDiff, a diffusion policy", "polarity": 0},
        {"type": "dataset", "name": "ImageNet", "evidence_quote": "We evaluate on ImageNet.", "polarity": 0},  # not in text
        {"type": "method", "name": "transformer", "evidence_quote": "We propose DexDiff", "polarity": 0},  # name not in quote
    ]}
    ex = LLMExtractor(LLMClient(provider=FakeProvider(payload), budget_usd=1.0))
    out = ex.extract(P)
    assert [e.text for e in out] == ["DexDiff"]
    assert ex.rejected_by_paper[1] == 2


def test_extraction_service_is_incremental(db):
    d = get_or_create_domain(db, "t")
    from rae.sources.base import RawPaper

    for i in range(3):
        upsert_paper(db, d, RawPaper("x", f"s{i}", f"Test paper {i} on diffusion policy", ABS), IngestStats())
    db.commit()
    st1 = run_extraction(db, d.id, "rule")
    st2 = run_extraction(db, d.id, "rule")
    assert st1["papers"] == 3 and st2["papers"] == 0
    assert db.scalars(select(PaperExtraction)).all()
    for e in db.scalars(select(Element)):
        p = db.get(Paper, e.paper_id)
        src = {"title": p.title, "abstract": p.abstract}[e.field]
        assert src[e.char_start : e.char_end] == e.evidence


def test_extraction_failure_is_recorded(db):
    d = get_or_create_domain(db, "t")
    from rae.sources.base import RawPaper

    upsert_paper(db, d, RawPaper("x", "s1", "Test paper", ABS), IngestStats())
    db.commit()

    class Boom:
        name, version = "boom", "1"

        def extract(self, p):
            raise RuntimeError("boom")

    st = run_extraction(db, d.id, Boom())
    assert st["failed"] == 1
    assert db.scalars(select(PaperExtraction)).one().status == "failed"


def test_digits_kept_and_generic_concepts_dropped():
    p = PaperText(2, "3D Hand Reconstruction for Robotic Hands",
                  "Prior approaches struggle with significant challenges in unstructured environments. We propose "
                  "HandNet, a 6-DoF grasp synthesis network. We evaluate in a simulation environment.")
    got = {(e.type, e.text) for e in RuleExtractor().extract(p)}
    texts = {t for _, t in got}
    assert any("3D" in t for t in texts) and not any(t.startswith("D ") for t in texts)
    assert not {"Prior approaches", "significant challenges", "unstructured environments"} & texts
    assert ("dataset", "simulation environment") in got


def test_corpus_level_acronym_merge(db):
    from sqlalchemy import select as sel

    from rae.db.models import Concept
    from rae.sources.base import RawPaper

    d = get_or_create_domain(db, "acr")
    texts = ["We propose a vision-language-action (VLA) model for dexterous grasping. The VLA works.",
             "We introduce a new vision-language-action (VLA) policy for in-hand manipulation.",
             "We propose a VLA for dexterous hands."]
    for i, t in enumerate(texts):
        upsert_paper(db, d, RawPaper("x", f"a{i}", f"Test acronym paper {i}", t), IngestStats())
    db.commit()
    st = run_extraction(db, d.id, "rule")
    assert st["acronyms_merged"] >= 1
    from rae.db.models import Element as El

    live = {c.name for c in db.scalars(sel(Concept).join(El, El.concept_id == Concept.id)
                                     .where(Concept.type == "method"))}
    assert "vla" not in live and "vision language action" in live
    # the merged row is kept (older snapshots may refer to it) and a re-run is a no-op
    assert db.scalars(sel(Concept).where(Concept.name == "vla")).first() is not None
    assert run_extraction(db, d.id, "rule")["acronyms_merged"] == 0


def test_view_uses_latest_extractor_version_only(db):
    from rae.core.corpus import CorpusView
    from rae.sources.base import RawPaper

    d = get_or_create_domain(db, "ver")
    upsert_paper(db, d, RawPaper("x", "v1", "Test paper on diffusion policy", ABS), IngestStats())
    db.commit()

    class Old(RuleExtractor):
        version = "0.9"

    run_extraction(db, d.id, Old())
    n_old = len(CorpusView.load(db, d.id).elements)
    run_extraction(db, d.id, "rule")
    v = CorpusView.load(db, d.id)
    assert n_old > 0 and len(v.elements) == len(db.scalars(select(Element).where(Element.extractor_version == RuleExtractor.version)).all())


def test_variant_merge_and_generic_tails(db):
    from sqlalchemy import select as sel

    from rae.core.text import canonical_key
    from rae.db.models import Concept, Element
    from rae.sources.base import RawPaper

    assert canonical_key("machine learning techniques") == "machine learning"
    assert canonical_key("complex dexterous manipulation tasks") == "dexterous manipulation"
    d = get_or_create_domain(db, "var")
    texts = ["We propose a diffusion transformer for dexterous grasping.",
             "We present a diffusion transformer model for in-hand manipulation.",
             "Our approach leverages a diffusion transformer for tool use."]
    for i, t in enumerate(texts):
        upsert_paper(db, d, RawPaper("x", f"v{i}", f"Variant paper {i}", t), IngestStats())
    db.commit()
    st = run_extraction(db, d.id, "rule")
    assert st["variants_merged"] == 1
    live = {c.name for c in db.scalars(sel(Concept).join(Element, Element.concept_id == Concept.id))}
    assert "diffusion transformer" in live and "diffusion transformer model" not in live


def test_rule_extractor_v12_drops_materials_signals_and_shouting():
    ex = RuleExtractor()
    p = PaperText(1, "DEXTERITY: learning dexterous skills",
                  "Robot dexterity is hard. We propose a policy using PDMS skins and EMG signals. "
                  "State-of-the-art approaches fail to address upper-limb loss. Soft hands have garnered "
                  "significant attention. Compared with healthy controls, we use a contrastive loss.")
    els = [(e.type, e.text) for e in ex.extract(p) if e.type != "conclusion"]
    methods = {t for ty, t in els if ty == "method"}
    assert "DEXTERITY" not in methods and "PDMS" not in methods and "EMG" not in methods
    assert ("object", "PDMS") in els and ("object", "EMG") in els
    assert not any("upper-limb loss" in t or "attention" in t or "healthy controls" in t or "approaches" in t
                   for _, t in els)
    assert "contrastive loss" in methods


def test_rule_extractor_v13_types():
    ex = RuleExtractor()
    p = PaperText(1, "GPU-Accelerated world-action model for LEAP Hand grasping",
                  "We propose fine-tuning a world-action model with model predictive control (MPC) and fiber Bragg "
                  "grating (FBG) sensors. Sensing remains a critical bottleneck for fine-grained control. "
                  "Our method uses impedance control on ROS.")
    els = {(e.type, e.text) for e in ex.extract(p) if e.type != "conclusion"}
    assert ("method", "model predictive control") in els and ("method", "impedance control") in els
    assert ("object", "LEAP") in els and ("object", "fiber Bragg grating") in els
    assert ("method", "fine-tuning") in els
    texts = {t for _, t in els}
    assert not texts & {"GPU-Accelerated", "critical bottleneck", "fine-grained control", "ROS"}


def test_rule_extractor_v14_vague_problems_and_named_entities():
    ex = RuleExtractor()
    p = PaperText(1, "SoftHand grasping with FEM-based design",
                  "We propose a residual policy for the SoftHand and evaluate it on six real-world tasks. "
                  "Object interaction remains a challenge, and generalization is difficult. We address "
                  "collaboration with IoT devices using machine learning and the finite element method (FEM).")
    els = {(e.type, e.text) for e in ex.extract(p) if e.type != "conclusion"}
    texts = {t.lower() for _, t in els}
    assert ("object", "SoftHand") in els
    assert not {t for ty, t in els if ty == "method"} & {"SoftHand", "FEM", "IoT", "machine learning"}
    assert ("theory", "FEM") in els or ("theory", "finite element method") in els
    assert not texts & {"six real-world tasks", "real-world tasks", "object interaction", "generalization",
                        "collaboration", "iot"}
    assert ("method", "residual policy") in els


def test_type_conflicts_and_display_names(db):
    from sqlalchemy import select as sel

    from rae.db.models import Concept
    from rae.extract.service import display_form, merge_type_conflicts, refresh_all_display_names
    from rae.sources.base import RawPaper

    assert display_form("Impedance Control Approaches") == "impedance control"
    assert display_form("Unified World Action Model") == "unified world action model"
    assert display_form("DexNet") == "DexNet" and display_form("MPC") == "MPC"
    d = get_or_create_domain(db, "types")
    upsert_paper(db, d, RawPaper("x", "t0", "Typing", "MPC."), IngestStats())
    db.commit()
    pid = db.scalars(select(Paper.id)).first()
    meth = Concept(type="method", name="mpc", display_name="MPC", aliases=["MPC"])
    prob = Concept(type="problem", name="mpc", display_name="MPC", aliases=["MPC"])
    db.add_all([meth, prob])
    db.flush()
    for _ in range(4):
        db.add(Element(paper_id=pid, concept_id=meth.id, type="method", text="MPC", evidence="MPC.", field="abstract",
                       char_start=0, char_end=3, confidence=0.5, extractor="rule", extractor_version="x"))
    db.add(Element(paper_id=pid, concept_id=prob.id, type="problem", text="MPC", evidence="MPC.", field="abstract",
                   char_start=0, char_end=3, confidence=0.5, extractor="rule", extractor_version="x"))
    db.commit()
    assert merge_type_conflicts(db)["type_conflicts_merged"] == 1
    types = {ty for (ty,) in db.execute(sel(Element.type).where(Element.text == "MPC"))}
    assert types == {"method"}
    refresh_all_display_names(db)
    assert db.get(Concept, meth.id).display_name == "MPC"


def test_rule_extractor_v15_adjective_with_generic_tail():
    ex = RuleExtractor()
    p = PaperText(1, "Hierarchical approach to contact-rich tasks",
                  "We propose a hybrid approach and a learning-based method for dexterous tasks such as "
                  "peg insertion tasks. Our diffusion policy method is evaluated on assembly tasks.")
    keys = {canonical_key(e.text) for e in ex.extract(p) if e.type != "conclusion"}
    assert not keys & {"hierarchical", "contact rich", "hybrid", "learning based", "dexterous"}
    assert {"peg insertion", "assembly", "diffusion policy"} <= keys
