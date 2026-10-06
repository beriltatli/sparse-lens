import json
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from config import ROOT, load_config
from data.minimality import assert_disjoint_splits, assert_fixed_length_per_family, assert_minimal
from data.templates import CONDITIONS, SUBJECT_POS, generate_pairs, pair_to_json
from evaluate.provenance import write_result

PAIRS_PATH = ROOT / "data" / "generated" / "pairs.jsonl"


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def main() -> None:
    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    pairs, vocab = generate_pairs(tok, cfg["data"]["pairs_per_family"], cfg["data"]["select_frac"], cfg["seed"])
    for p in pairs:
        assert_minimal(p)
    assert_fixed_length_per_family(pairs)
    assert_disjoint_splits(pairs)

    PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PAIRS_PATH, "w") as f:
        for p in pairs:
            f.write(json.dumps(pair_to_json(p)) + "\n")

    stats: dict[str, dict] = {}
    subjects: dict[str, set[str]] = defaultdict(set)
    for c in CONDITIONS:
        sents = [(p, s) for p in pairs for s in p.sentences() if s.condition == c]
        lengths = sorted({len(s.ids) for _, s in sents})
        subjects[c] = {p.subject for p, _ in sents}
        stats[c] = {
            "n_sentences": len(sents),
            "n_plural_subject": sum(s.plural for _, s in sents),
            "n_select": sum(p.split == "select" for p, _ in sents),
            "n_eval": sum(p.split == "eval" for p, _ in sents),
            "token_length": lengths,
            # tokens strictly between the subject and the position whose next-token prediction is the verb
            "subject_to_verb_tokens": [n - 1 - SUBJECT_POS for n in lengths],
            "n_subject_lemmas": len(subjects[c]),
            "example": sents[0][1].text + " ___",
        }
    for c in CONDITIONS:
        stats[c]["subject_jaccard_vs_simple"] = round(jaccard(subjects[c], subjects["simple"]), 3)

    print(f"{'condition':15s} {'n':>4s} {'pl':>4s} {'sel':>4s} {'eval':>4s} {'len':>4s} {'dist':>4s} {'J':>5s}  example")
    for c, st in stats.items():
        print(f"{c:15s} {st['n_sentences']:4d} {st['n_plural_subject']:4d} {st['n_select']:4d} {st['n_eval']:4d} "
              f"{st['token_length'][0]:4d} {st['subject_to_verb_tokens'][0]:4d} {st['subject_jaccard_vs_simple']:5.2f}  "
              f"{st['example']}")
    print("dropped (not single-token):", {k: v for k, v in vocab.dropped.items() if v})
    print(f"pairs: {len(pairs)}, all token-minimal at position {SUBJECT_POS}; selection split disjoint by subject")
    write_result("dataset", {"conditions": stats, "dropped_words": vocab.dropped,
                             "n_pairs": len(pairs), "subject_pos": SUBJECT_POS}, device="cpu")


if __name__ == "__main__":
    main()
