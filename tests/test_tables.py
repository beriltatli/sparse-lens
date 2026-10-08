from data.templates import CONDITIONS
from evaluate.tables import format_probe_vs_causal, probe_vs_causal


def _fake(n_rand=3):
    eff = lambda drop, flip: {"drop": drop, "flip_rate": flip, "clean_ld": 4.0}
    effects = {c: {"probe": eff(0.1, 0.0), "dom": eff(0.8, 0.6),
                   **{f"rand{i}": eff([0.01, -0.05, 0.02][i], [0.0, 0.0, 0.1][i]) for i in range(n_rand)}}
               for c in CONDITIONS}
    site = {"effects": effects, "probe_accuracy_eval": {c: 0.99 for c in CONDITIONS},
            "general_ce_increase": {"probe": 0.001, "dom": 0.002, "pc1": 0.5,
                                    **{f"rand{i}": 0.0 for i in range(n_rand)}},
            "clean_ce": 4.43}
    return {"n_random": n_rand, "per_site": {"6": {"subject": site}}}


def test_random_columns_report_mean_and_worst_case():
    row = probe_vs_causal(_fake(), 6, "subject")[0]
    assert abs(row["rand_drop_mean"] - (-0.02 / 3)) < 1e-9
    assert row["rand_drop_absmax"] == 0.05 and row["rand_flip_max"] == 0.1


def test_format_has_every_condition():
    text = format_probe_vs_causal(_fake(), 6, "subject")
    assert all(c in text for c in CONDITIONS) and "PC1 0.5000" in text
