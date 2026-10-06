import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Literal

from transformers import PreTrainedTokenizerBase

from data import words

Family = Literal["simple", "pp", "pp2", "rc", "long"]
FAMILIES: tuple[Family, ...] = ("simple", "pp", "pp2", "rc", "long")
CONDITIONS: tuple[str, ...] = (
    "simple", "pp_matched", "pp_attractor", "pp2_matched", "pp2_attractor",
    "rc_matched", "rc_attractor", "long",
)

# Token index of the subject noun in every template: <|endoftext|> The ADJ N ...
# Patching and probing index into this position, so every template must keep the subject
# third after BOS; assert_minimal checks it on every pair.
SUBJECT_POS = 3


@dataclass(frozen=True)
class Sentence:
    text: str
    ids: tuple[int, ...]
    plural: bool
    condition: str


@dataclass(frozen=True)
class MinimalPair:
    family: Family
    pair_id: int
    subject: str
    split: Literal["select", "eval"]
    singular: Sentence
    plural: Sentence
    fillers: dict[str, str] = field(default_factory=dict)

    def sentences(self) -> tuple[Sentence, Sentence]:
        return self.singular, self.plural


def single_token(tok: PreTrainedTokenizerBase, word: str) -> bool:
    return len(tok.encode(" " + word)) == 1


@dataclass
class Vocab:
    subjects: list[tuple[str, str]]
    pp_nouns: list[tuple[str, str]]
    rc_nouns: list[tuple[str, str]]
    rc_verbs: list[tuple[str, str]]
    prepositions: list[str]
    adjectives: list[str]
    pad_adverbs: list[str]
    pad_degree: list[str]
    dropped: dict[str, list[str]]


def build_vocab(tok: PreTrainedTokenizerBase) -> Vocab:
    # Every word must be one token with its leading space, in both number forms. That keeps
    # each template's length fixed, so the subject and verb positions never move.
    dropped: dict[str, list[str]] = {}

    def keep_pairs(name: str, pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        ok = [p for p in pairs if single_token(tok, p[0]) and single_token(tok, p[1])]
        dropped[name] = [f"{a}/{b}" for a, b in pairs if (a, b) not in ok]
        return ok

    def keep(name: str, ws: list[str]) -> list[str]:
        ok = [w for w in ws if single_token(tok, w)]
        dropped[name] = [w for w in ws if w not in ok]
        return ok

    return Vocab(
        subjects=keep_pairs("subjects", words.SUBJECTS),
        pp_nouns=keep_pairs("pp_nouns", words.PP_NOUNS),
        rc_nouns=keep_pairs("rc_nouns", words.RC_NOUNS),
        rc_verbs=keep_pairs("rc_verbs", words.RC_VERBS),
        prepositions=keep("prepositions", words.PREPOSITIONS),
        adjectives=keep("adjectives", words.ADJECTIVES),
        pad_adverbs=keep("pad_adverbs", words.PAD_ADVERBS),
        pad_degree=keep("pad_degree", words.PAD_DEGREE),
        dropped=dropped,
    )


def _num(pair: tuple[str, str], plural: bool) -> str:
    return pair[1] if plural else pair[0]


# The condition label depends on the subject's number, because the attractor noun is fixed
# within a pair: one member of a pp/pp2/rc pair is an attractor sentence, the other is matched.
def _tail(family: Family, f: dict, attractor_plural: bool) -> tuple[str, Callable[[bool], str]]:
    if family == "simple":
        return "", lambda _p: "simple"
    if family == "long":
        return (f", {f['adv1']} and {f['degree']} {f['adv2']},", lambda _p: "long")
    if family == "pp":
        tail = f" {f['prep1']} the {_num(f['n1'], attractor_plural)}"
        return tail, lambda p: "pp_attractor" if p != attractor_plural else "pp_matched"
    if family == "pp2":
        # Both PP nouns share a number, so a pp2 attractor sentence has two opposite-number nouns.
        tail = (f" {f['prep1']} the {_num(f['n1'], attractor_plural)}"
                f" {f['prep2']} the {_num(f['n2'], attractor_plural)}")
        return tail, lambda p: "pp2_attractor" if p != attractor_plural else "pp2_matched"
    if family == "rc":
        # Object relative clause; the embedded verb agrees with the embedded noun, which is fixed
        # within the pair, so only the main subject's number changes.
        verb = f["rc_verb"][0] if attractor_plural else f["rc_verb"][1]
        tail = f" that the {_num(f['rc_noun'], attractor_plural)} {verb}"
        return tail, lambda p: "rc_attractor" if p != attractor_plural else "rc_matched"
    raise ValueError(family)


def _draw(family: Family, rng: random.Random, v: Vocab) -> dict:
    f: dict = {"subject": rng.choice(v.subjects), "adj": rng.choice(v.adjectives)}
    if family == "long":
        f["adv1"], f["adv2"] = rng.sample(v.pad_adverbs, 2)
        f["degree"] = rng.choice(v.pad_degree)
    elif family == "pp":
        f["prep1"], f["n1"] = rng.choice(v.prepositions), rng.choice(v.pp_nouns)
    elif family == "pp2":
        f["prep1"], f["prep2"] = rng.choice(v.prepositions), rng.choice(v.prepositions)
        f["n1"], f["n2"] = rng.sample(v.pp_nouns, 2)
    elif family == "rc":
        f["rc_noun"], f["rc_verb"] = rng.choice(v.rc_nouns), rng.choice(v.rc_verbs)
    f["attractor_plural"] = rng.random() < 0.5
    return f


def _key(f: dict) -> tuple:
    return tuple(sorted((k, str(val)) for k, val in f.items()))


def _encode(tok: PreTrainedTokenizerBase, text: str) -> tuple[int, ...]:
    # GPT-2 has no BOS of its own; <|endoftext|> is what it saw at document starts in training.
    return (tok.eos_token_id, *tok.encode(text))


def subject_split(v: Vocab, select_frac: float, seed: int) -> dict[str, Literal["select", "eval"]]:
    lemmas = sorted(s for s, _ in v.subjects)
    random.Random(seed).shuffle(lemmas)
    n_select = round(select_frac * len(lemmas))
    return {lem: ("select" if i < n_select else "eval") for i, lem in enumerate(lemmas)}


def generate_pairs(
    tok: PreTrainedTokenizerBase, pairs_per_family: int, select_frac: float, seed: int
) -> tuple[list[MinimalPair], Vocab]:
    v = build_vocab(tok)
    split = subject_split(v, select_frac, seed)
    rng = random.Random(seed)
    pairs: list[MinimalPair] = []
    for family in FAMILIES:
        seen: set[tuple] = set()
        tries = 0
        while len(seen) < pairs_per_family:
            tries += 1
            if tries > 100 * pairs_per_family:
                raise RuntimeError(f"{family}: only {len(seen)} distinct combinations available")
            f = _draw(family, rng, v)
            if _key(f) in seen:
                continue
            seen.add(_key(f))
            tail, condition = _tail(family, f, f["attractor_plural"])
            sents = []
            for plural in (False, True):
                text = f"The {f['adj']} {_num(f['subject'], plural)}{tail}"
                sents.append(Sentence(text, _encode(tok, text), plural, condition(plural)))
            fillers = {k: (val if isinstance(val, str) else str(val)) for k, val in f.items() if k != "subject"}
            pairs.append(MinimalPair(family, len(pairs), f["subject"][0], split[f["subject"][0]],
                                     sents[0], sents[1], fillers))
    return pairs, v


def pair_to_json(p: MinimalPair) -> dict:
    return asdict(p)
