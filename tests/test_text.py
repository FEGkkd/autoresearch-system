from rae.core.text import candidate_phrases, canonical_key, hamming, normalize_title, simhash, split_sentences


def test_sentence_offsets_are_exact():
    t = "We propose X.  Results show gains!  Robots fail? Yes."
    for s, e, sent in split_sentences(t):
        assert t[s:e] == sent


def test_canonical_key_normalises_plurals_and_modifiers():
    assert canonical_key("Diffusion Policies") == "diffusion policy"
    assert canonical_key("the real quadruped robots") == "quadruped robot"
    assert canonical_key("real") == "real"


def test_candidate_phrases_split_on_verbs():
    s = "DexDiff improves success rate with reinforcement learning"
    assert [p for _, _, p in candidate_phrases(s)] == ["DexDiff", "success rate", "reinforcement learning"]


def test_simhash_near_duplicates():
    a = simhash("diffusion policy for dexterous robotic manipulation of deformable objects in clutter")
    b = simhash("diffusion policy for dexterous robotic manipulation of deformable objects in clutter scenes")
    c = simhash("quantum chemistry of transition metal catalysts")
    assert hamming(a, b) < hamming(a, c)


def test_normalize_title():
    assert normalize_title("Sim-to-Real: A $\\lambda$ Study!") == "sim to real a study"
