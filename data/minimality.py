from collections.abc import Iterable

from data.templates import SUBJECT_POS, MinimalPair


class NotMinimal(AssertionError):
    pass


def assert_minimal(pair: MinimalPair) -> None:
    # String-level minimality is not enough: "key," and "keys," could tokenize differently and
    # shift every later position. Compare token ids.
    a, b = pair.singular.ids, pair.plural.ids
    if len(a) != len(b):
        raise NotMinimal(f"pair {pair.pair_id}: lengths {len(a)} != {len(b)}")
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if diff != [SUBJECT_POS]:
        raise NotMinimal(f"pair {pair.pair_id}: differs at {diff}, expected [{SUBJECT_POS}]")


def assert_fixed_length_per_family(pairs: Iterable[MinimalPair]) -> None:
    # Within a family every sentence has the same length, so the verb is always predicted at the
    # same index and per-position averages in the layer sweep are well defined.
    lengths: dict[str, set[int]] = {}
    for p in pairs:
        lengths.setdefault(p.family, set()).update({len(p.singular.ids), len(p.plural.ids)})
    bad = {f: sorted(ls) for f, ls in lengths.items() if len(ls) != 1}
    if bad:
        raise NotMinimal(f"families with more than one length: {bad}")


def assert_disjoint_splits(pairs: Iterable[MinimalPair]) -> None:
    by_split: dict[str, set[str]] = {"select": set(), "eval": set()}
    for p in pairs:
        by_split[p.split].add(p.subject)
    shared = by_split["select"] & by_split["eval"]
    if shared:
        raise AssertionError(f"subject nouns on both sides of the selection split: {sorted(shared)}")
