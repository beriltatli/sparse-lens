import dataclasses

import pytest

from data.minimality import NotMinimal, assert_disjoint_splits, assert_fixed_length_per_family, assert_minimal
from data.templates import CONDITIONS, SUBJECT_POS


def test_every_pair_is_token_minimal_at_the_subject(pairs):
    for p in pairs:
        assert_minimal(p)


def test_minimality_check_rejects_a_two_token_difference(pairs):
    p = pairs[0]
    bad_ids = list(p.plural.ids)
    bad_ids[1] += 1
    bad = dataclasses.replace(p, plural=dataclasses.replace(p.plural, ids=tuple(bad_ids)))
    with pytest.raises(NotMinimal):
        assert_minimal(bad)


def test_fixed_length_and_disjoint_split(pairs):
    assert_fixed_length_per_family(pairs)
    assert_disjoint_splits(pairs)


def test_verbs_are_single_tokens(cfg, tok):
    for vp in cfg["data"]["verb_pairs"]:
        assert all(len(tok.encode(" " + v)) == 1 for v in vp)


def test_conditions_labels_follow_attractor_number(pairs):
    for p in pairs:
        if p.family in ("pp", "pp2", "rc"):
            # exactly one member of the pair has an opposite-number attractor
            assert {p.singular.condition, p.plural.condition} == {f"{p.family}_matched", f"{p.family}_attractor"}
    assert {s.condition for p in pairs for s in p.sentences()} == set(CONDITIONS)


def test_subject_token_is_the_noun(pairs, tok):
    for p in pairs[:50]:
        assert tok.decode([p.singular.ids[SUBJECT_POS]]).strip() == p.subject
