"""Tests for the torch-free PreSelect-style prototype (``ddm.preselect``).

Run locally without the repo conftest (it imports torch, which this box does not
have)::

    python -m pytest tests/test_ddm_preselect.py --noconftest -q

Nothing here touches the network: the pool ladder is exercised with monkeypatched
fetchers, and the offline fallback is tested explicitly.
"""
from __future__ import annotations

import json
import math
import random

import pytest

from ddm import preselect
from ddm.preselect import (
    BUCKETS,
    BigramLM,
    FastTextScorer,
    FeatureConfig,
    ProtoConfig,
    ScorerConfig,
    bucket_of,
    check_forbidden_claims,
    delta_nats,
    equal_budget_ab,
    feature_counts,
    fetch_pool,
    make_doc,
    make_splits,
    quantile_threshold,
    rank_agreement,
    render_markdown,
    run_prototype,
    select_top,
    softmax,
    spearman,
    trimmed_stream,
    unique_bigram_ratio,
    word_ids,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _synthetic_pool(n: int = 400, seed: int = 0, short_docs: int = 0):
    """Deterministic synthetic pool (no network, no real corpus)."""
    rnd = random.Random(seed)
    vocab = [f"w{i}" for i in range(600)]
    docs = []
    for i in range(n):
        n_words = 4 if i < short_docs else 60
        text = " ".join(rnd.choice(vocab) for _ in range(n_words))
        docs.append(make_doc(text, source="synthetic", offset=i))
    return docs


def _quick_config(**overrides) -> ProtoConfig:
    """A fast config: 400 docs (the ``--quick`` size), few epochs, narrow dim."""
    base = dict(
        pool_size=400, epochs=2, dim=8, seed=0, allow_network=False,
        pool_source="synthetic",
    )
    base.update(overrides)
    return ProtoConfig(**base)


def _set_row(scorer: FastTextScorer, idx: int, values) -> None:
    """Pin one embedding row so a hand-computed gradient can be checked."""
    base = int(idx) * int(scorer.config.dim)
    for k, value in enumerate(values):
        scorer._table[base + k] = float(value)
    scorer._initialised[idx] = 1


# ---------------------------------------------------------------------------
# 1. Features and buckets
# ---------------------------------------------------------------------------
def test_bucket_indices_are_in_range_and_stable():
    for token in ("a", "hello", "</s>", "hello\x1fworld", "zzzz" * 40):
        idx = bucket_of(token)
        assert 0 <= idx < BUCKETS
        assert idx == bucket_of(token)  # deterministic across calls


def test_feature_counts_are_deduped_with_occurrence_counts():
    counts = feature_counts("Hello hello world")
    assert all(0 <= idx < BUCKETS for idx in counts)
    assert sum(counts.values()) == 1 + 3 + 2  # </s> + unigrams + bigrams
    # "hello" appears twice: one bucket, count 2 (not two entries).
    assert counts[bucket_of("hello")] == 2
    assert counts[bucket_of("world")] == 1


def test_bigrams_use_the_1f_separator_and_char_ngrams_are_optional():
    counts = feature_counts("alpha beta")
    assert bucket_of("alpha\x1fbeta") in counts
    assert bucket_of("alpha") in counts
    with_chars = feature_counts("alpha beta", FeatureConfig(char_ngrams=True))
    assert sum(with_chars.values()) > sum(counts.values())


# ---------------------------------------------------------------------------
# 2. Softmax and the hand-checked gradient at d = 2
# ---------------------------------------------------------------------------
def test_softmax_is_stable_and_normalised():
    assert softmax([0.0, 0.0]) == [0.5, 0.5]
    assert softmax([1000.0, 0.0])[0] == pytest.approx(1.0, abs=1e-12)
    probs = softmax([-3.5, 2.25])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[1] > probs[0]


def test_scorer_gradient_matches_the_hand_computed_update_at_dim_two():
    scorer = FastTextScorer(ScorerConfig(dim=2, lr0=0.3, epochs=1, seed=0))
    b0, b1 = 11, 29
    _set_row(scorer, b0, (1.0, 0.0))
    _set_row(scorer, b1, (0.0, 1.0))
    scorer.weights = [[1.0, 0.0], [0.0, 1.0]]
    scorer.biases = [0.0, 0.0]
    feats = {b0: 1, b1: 1}  # h = (0.5, 0.5), z = (0.5, 0.5), p = (0.5, 0.5)

    lr = 0.2
    scorer.train_step(feats, label=1, lr=lr)

    # g_z = p - onehot(1) = (0.5, -0.5); g_h = W^T g_z = (0.5, -0.5)
    assert scorer.weights[0] == pytest.approx([1.0 - lr * 0.5 * 0.5, 0.0 - lr * 0.5 * 0.5])
    assert scorer.weights[1] == pytest.approx([0.0 - lr * -0.5 * 0.5, 1.0 - lr * -0.5 * 0.5])
    assert scorer.biases == pytest.approx([-lr * 0.5, lr * 0.5])
    # Each feature carries weight c/Σc = 0.5 of the embedding gradient.
    base0 = b0 * 2
    assert scorer._table[base0] == pytest.approx(1.0 - lr * 0.5 * 0.5, rel=1e-5)
    assert scorer._table[base0 + 1] == pytest.approx(0.0 - lr * 0.5 * -0.5, rel=1e-5)


def test_score_is_positive_class_logit_minus_negative_class_logit():
    scorer = FastTextScorer(ScorerConfig(dim=2, seed=0))
    b0 = 7
    _set_row(scorer, b0, (1.0, 0.0))
    scorer.weights = [[1.0, 0.0], [2.0, 0.0]]
    assert scorer.score_features({b0: 1}) == pytest.approx(1.0)  # z_pos(2) - z_neg(1)


def test_trained_scorer_ranks_the_positive_class_higher():
    """A separable toy problem: after training, positives must score higher."""
    scorer = FastTextScorer(ScorerConfig(dim=16, lr0=0.3, epochs=10, seed=0))
    pos_docs = ["alpha beta gamma delta epsilon zeta eta theta"] * 6
    neg_docs = ["nu xi omicron pi rho sigma tau upsilon"] * 6
    examples = [(feature_counts(t), 1) for t in pos_docs]
    examples += [(feature_counts(t), 0) for t in neg_docs]
    scorer.fit(examples)
    pos_score = scorer.score(pos_docs[0])
    neg_score = scorer.score(neg_docs[0])
    assert pos_score > neg_score
    assert rank_agreement([pos_score, neg_score], [1, 0]) == 1.0


# ---------------------------------------------------------------------------
# 3. Determinism
# ---------------------------------------------------------------------------
def test_same_seed_gives_identical_training_and_scores():
    docs = ["alpha beta gamma delta epsilon zeta eta theta"] * 5
    neg = ["nu xi omicron pi rho sigma tau upsilon"] * 5
    examples = [(feature_counts(t), 1) for t in docs] + [
        (feature_counts(t), 0) for t in neg
    ]

    def _train(seed: int) -> list:
        scorer = FastTextScorer(ScorerConfig(dim=8, epochs=3, seed=seed))
        scorer.fit(examples)
        return [scorer.score_features(feats) for feats, _ in examples]

    assert _train(0) == _train(0)
    assert _train(0) != _train(1)


def test_prototype_run_is_deterministic_for_a_fixed_pool():
    pool = _synthetic_pool(120)
    first = run_prototype(_quick_config(), docs=pool)
    second = run_prototype(_quick_config(), docs=pool)
    assert first["selection"]["selected_score_mean"] == second["selection"]["selected_score_mean"]
    assert first["splits"] == second["splits"]
    assert first["bottom_line"]["selected_minus_random_mean_delta_nats"] == (
        second["bottom_line"]["selected_minus_random_mean_delta_nats"]
    )


# ---------------------------------------------------------------------------
# 4. Short-document accounting
# ---------------------------------------------------------------------------
def test_short_documents_are_counted_excluded_from_training_and_still_scored():
    scorer = FastTextScorer(ScorerConfig(dim=8, epochs=1, seed=0))
    short = "only four words here"
    value = scorer.score(short)
    assert isinstance(value, float)
    assert scorer.short_docs_scored == 1

    # Mixed pool: every short document is still scored, and the exclusion
    # accounting balances against the labelled set.
    pool = _synthetic_pool(120, short_docs=12)
    result = run_prototype(_quick_config(), docs=pool)
    assert result["scorer"]["short_docs_scored"] >= 12
    labelled_train = (
        result["signal"]["n_positives"] + result["signal"]["n_negatives"]
        - result["scorer"]["scorer_val_docs"]
    )
    assert (
        result["scorer"]["scorer_train_docs"] + result["scorer"]["short_docs_excluded"]
        == labelled_train
    )


def test_a_pool_of_short_documents_trains_on_nothing_but_still_selects():
    pool = [
        make_doc(" ".join(f"tiny{i}" for i in range(4)), source="synthetic", offset=i)
        for i in range(120)
    ]
    result = run_prototype(_quick_config(), docs=pool)
    assert result["scorer"]["scorer_train_docs"] == 0
    assert result["scorer"]["short_docs_excluded"] >= 1
    assert result["splits"]["n_selected"] > 0


# ---------------------------------------------------------------------------
# 5. Δ sign convention
# ---------------------------------------------------------------------------
def test_delta_prefers_documents_that_overlap_the_late_reference_text():
    early_words = [f"alpha{i}" for i in range(12)]
    late_words = [f"beta{i}" for i in range(12)]
    early_docs = [" ".join(early_words)] * 2
    late_docs = [" ".join(late_words)] * 8
    ref_ids = [word_ids(t) for t in early_docs + late_docs]
    early = BigramLM.from_token_ids(ref_ids[:2], alpha=1.0)
    late = BigramLM.from_token_ids(ref_ids, alpha=1.0)

    overlapping = delta_nats(early, late, word_ids(" ".join(late_words)))
    non_overlapping = delta_nats(early, late, word_ids(" ".join(early_words)))
    assert overlapping is not None and non_overlapping is not None
    assert overlapping > non_overlapping
    assert overlapping > 0.0


def test_delta_is_none_for_documents_without_a_bigram():
    lm = BigramLM.from_token_ids([word_ids("alpha beta")])
    assert delta_nats(lm, lm, word_ids("single")) is None


def test_bigram_lm_probabilities_are_normalised_and_never_zero():
    lm = BigramLM.from_token_ids([word_ids("a b a b a b")], alpha=1.0)
    unseen = bucket_of("never-seen-token")
    assert math.exp(lm.logprob(None, unseen)) == pytest.approx(lm.unigram_prob(unseen))
    assert lm.logprob(bucket_of("a"), unseen) > -math.inf
    assert 0.0 < lm.unigram_prob(unseen) < 1.0


# ---------------------------------------------------------------------------
# 6. Quantile selection
# ---------------------------------------------------------------------------
def test_quantile_threshold_is_monotone_in_the_quantile():
    """Keeping more of the pool can only lower the cut (monotone decreasing)."""
    scores = [float(i) for i in range(100)]
    thresholds = [quantile_threshold(scores, q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
    assert thresholds == sorted(thresholds, reverse=True)
    assert quantile_threshold(scores, 0.0) == math.inf
    assert quantile_threshold(scores, 1.0) == -math.inf


def test_select_top_keeps_the_requested_fraction_and_the_highest_scores():
    scores = [float(i % 50) for i in range(100)]
    indices = list(range(100))
    selected = select_top(scores, indices, 0.3)
    assert len(selected) == 30
    kept = sorted(scores[i] for i in selected)
    dropped = sorted(scores[i] for i in indices if i not in selected)
    assert min(kept) >= max(dropped)


# ---------------------------------------------------------------------------
# 7. Equal-budget harness
# ---------------------------------------------------------------------------
def test_trimmed_stream_keeps_the_budget_and_the_order():
    stream = trimmed_stream([[1, 2, 3], [4, 5, 6]], budget=4)
    assert stream == [1, 2, 3, 4]
    assert trimmed_stream([[1, 2]], budget=None) == [1, 2]


def test_equal_budget_ab_uses_the_same_token_budget_for_both_arms():
    selected = [word_ids("alpha beta gamma delta " * 5)]
    random_arm = [word_ids("nu xi omicron " * 3)]
    val = [word_ids("alpha beta gamma")]
    result = equal_budget_ab(selected, random_arm, val, alpha=1.0)
    assert result["token_budget"] == min(len(selected[0]), len(random_arm[0]))
    assert result["circular_by_construction"] is True
    assert "not evidence" in result["label"]
    assert result["selected_mean_nll_nats"] is not None


def test_unique_bigram_ratio_is_a_fraction():
    assert unique_bigram_ratio([1, 2, 3, 4]) == 1.0
    assert unique_bigram_ratio([1, 1, 1, 1]) == pytest.approx(1 / 3, rel=1e-6)
    assert unique_bigram_ratio([1]) == 0.0


# ---------------------------------------------------------------------------
# 8. Splits, diagnostics
# ---------------------------------------------------------------------------
def test_splits_match_the_method_spec_at_pool_size_2000():
    splits = make_splits(2000, ProtoConfig())
    assert len(splits.val) == 300
    assert len(splits.main) == 1700
    assert len(splits.ref) == 680
    assert len(splits.label_pool) == 1020
    assert len(splits.random_arm) == 510
    assert not set(splits.val) & set(splits.main)


def test_quick_config_uses_the_400_document_size():
    quick = ProtoConfig().with_quick(True)
    assert quick.pool_size == 400
    splits = make_splits(400, quick)
    assert len(splits.val) == 60
    assert len(splits.main) == 340
    assert len(splits.ref) == 136


def test_rank_agreement_and_spearman_are_bounded_and_signed():
    assert rank_agreement([2.0, 1.0], [1, 0]) == 1.0
    assert rank_agreement([1.0, 2.0], [1, 0]) == 0.0
    assert rank_agreement([1.0, 1.0], [1, 0]) == 0.5
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1, 1], [1, 2, 3, 4]) is None


# ---------------------------------------------------------------------------
# 9. Pool ladder and the offline skip
# ---------------------------------------------------------------------------
def test_offline_ladder_falls_back_to_repo_local_text(monkeypatch):
    def _boom(*args, **kwargs):
        raise OSError("network disabled in this test")

    monkeypatch.setattr(preselect, "fetch_c4_docs", _boom)
    monkeypatch.setattr(preselect, "fetch_gutenberg_docs", _boom)
    docs, source = fetch_pool(ProtoConfig(pool_size=50))
    assert docs
    assert source["pool_source"] == "repo-local (pipeline-validation only)"
    assert [a["ok"] for a in source["attempts"]] == [False, False, True]


def test_no_network_flag_never_tries_the_network(monkeypatch):
    def _boom(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("network must not be touched with --no-network")

    monkeypatch.setattr(preselect, "fetch_c4_docs", _boom)
    monkeypatch.setattr(preselect, "fetch_gutenberg_docs", _boom)
    docs, source = fetch_pool(ProtoConfig(pool_size=30, allow_network=False))
    assert docs
    assert source["attempts"][0]["reason"] == "disabled by --no-network"


def test_first_reachable_rung_wins(monkeypatch):
    monkeypatch.setattr(
        preselect, "fetch_c4_docs",
        lambda size, timeout=30.0: [make_doc("c4 text here", source="c4")] * 3,
    )
    docs, source = fetch_pool(ProtoConfig(pool_size=3))
    assert len(docs) == 3
    assert source["pool_source"].startswith("c4/en")
    assert source["attempts"][0]["ok"] is True


# ---------------------------------------------------------------------------
# 10. Artifact schema and the forbidden-claims guard
# ---------------------------------------------------------------------------
def test_artifact_schema_and_measured_stage_accounting():
    pool = _synthetic_pool(120)
    result = run_prototype(_quick_config(), docs=pool)

    assert result["schema_version"] == preselect.SCHEMA_VERSION
    assert result["experiment"] == preselect.EXPERIMENT_NAME
    for key in ("provenance", "config", "pool", "splits", "signal", "scorer",
                "selection", "stages", "budget", "bottom_line", "claims"):
        assert key in result

    expected_stages = {
        "hash_features", "ref_stage1", "ref_stage2", "delta_label",
        "scorer_train", "score_pool", "select", "ab_harness",
    }
    assert expected_stages.issubset(result["stages"])
    for row in result["stages"].values():
        assert {"count", "cpu_s", "cpu_s_per_1m_chars", "cpu_s_per_1m_tokens"} <= set(row)

    assert result["budget"]["cpu_s_total"] > 0
    assert result["budget"]["cpu_s_per_1m_chars"] > 0
    assert result["provenance"]["peak_rss_mib"] > 0
    assert result["bottom_line"]["harness_circular"] is True
    assert result["claims"]["forbidden_present"] == []
    # chars-per-token is either measured or an explicit assumption band.
    cpt = result["budget"]["chars_per_token"]
    assert cpt["measured"] in (True, False)
    assert cpt["chars_per_token"] is not None or cpt["assumption_band"]


def test_markdown_artifact_is_rendered_and_carries_the_disclaimers():
    pool = _synthetic_pool(80)
    result = run_prototype(_quick_config(), docs=pool)
    text = render_markdown(result)
    assert "not evidence" in text
    assert "30B-vs-300B" in text
    assert "not replicated" in text.lower()
    assert check_forbidden_claims(text) == []


def test_forbidden_claim_checker_flags_claims_but_not_disclaimers():
    assert check_forbidden_claims("the selected arm produces high-quality text")
    assert check_forbidden_claims("this benchmark proves that selection helps")
    assert check_forbidden_claims("No text-quality judgement is made here") == []
    assert check_forbidden_claims("This does not claim token efficiency") == []


def test_artifact_writes_atomically(tmp_path):
    pool = _synthetic_pool(80)
    result = run_prototype(_quick_config(), docs=pool)
    json_path = tmp_path / "preselect.json"
    md_path = tmp_path / "preselect.md"
    preselect.write_artifacts(result, json_path=str(json_path), md_path=str(md_path))
    assert json.loads(json_path.read_text())["experiment"] == preselect.EXPERIMENT_NAME
    assert md_path.read_text().startswith("# PreSelect-style CPU prototype")
    assert not list(tmp_path.glob("*.tmp.*"))
