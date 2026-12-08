"""Train two feed policies and replay their rankings on a held-out synthetic feed."""
import argparse
import json
from time import perf_counter_ns

import numpy as np
from lightgbm import LGBMClassifier


def positive_clicks(user_topic, item_topic, quality):
    """Latent relevance is used only by the simulator and the offline evaluator."""
    return 1 / (1 + np.exp(-(-3.2 + 3.8 * (user_topic == item_topic) + 1.5 * quality)))


def train_towers(user_topics, item_topics, rng, topic_count):
    """Independent topic embeddings trained with an in-batch softmax objective."""
    dimension = 12
    user_weights = rng.normal(0, 0.2, (topic_count, dimension))
    item_weights = rng.normal(0, 0.2, (topic_count, dimension))
    for _ in range(350):
        batch = rng.integers(0, len(user_topics), 64)
        u, v = user_topics[batch], item_topics[batch]
        left, right = user_weights[u], item_weights[v]
        logits = left @ right.T
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        # Items with the same topic embedding are interchangeable positives.
        targets = (v[:, None] == v[None, :]).astype(float)
        gradient = (probabilities - targets / targets.sum(axis=1, keepdims=True)) / len(v)
        np.add.at(user_weights, u, -0.9 * gradient @ right)
        np.add.at(item_weights, v, -0.9 * gradient.T @ left)
    return user_weights, item_weights


def rank_features(similarity, quality, count):
    return np.column_stack((similarity, quality, np.log1p(count)))


def ordered(scores, ids):
    return np.lexsort((ids, -scores))


def expected_ndcg(gains, chosen, k):
    discounts = 1 / np.log2(np.arange(k) + 2)
    ideal = np.sort(gains)[::-1][:k] @ discounts
    return float(gains[chosen[:k]] @ discounts / ideal) if ideal else 0.0


def replay(seed=7, requests=48, k=10):
    if requests < 1 or not 1 <= k <= 40:
        raise ValueError("requests must be positive and k must be between 1 and 40")
    rng = np.random.default_rng(seed)
    n_topics, warm, total = 8, 240, 288
    ids = np.arange(total)
    topics = ids % n_topics
    quality = rng.uniform(0, 1, total)
    affinity = rng.integers(n_topics, size=24000)
    impressions = rng.integers(warm, size=len(affinity))
    clicks = rng.random(len(affinity)) < positive_clicks(affinity, topics[impressions], quality[impressions])

    # Separate retrieval fitting, popularity estimation and ranker fitting in time.
    split = 12000
    positives = clicks[:split]
    user_weights, item_weights = train_towers(
        affinity[:split][positives], topics[impressions[:split][positives]], rng, n_topics)
    counts = np.bincount(impressions[:split], minlength=total)
    successes = np.bincount(impressions[:split][positives], minlength=total)
    ctr = (successes + 1) / (counts + 5)
    topic_scores = user_weights @ item_weights.T
    seen = impressions[split:]
    features = rank_features(topic_scores[affinity[split:], topics[seen]], quality[seen], counts[seen])
    model = LGBMClassifier(n_estimators=60, num_leaves=12, verbosity=-1, n_jobs=1, random_state=seed)
    model.fit(features, clicks[split:].astype(int))

    rows = {name: [] for name in ("historical_ctr", "learned_ranker")}
    example = {}
    for request_id, topic in enumerate(rng.integers(n_topics, size=requests)):
        scores = topic_scores[topic, topics]
        # Stable tie-breaking across same-topic embeddings for each simulated request.
        tie_break = rng.random(total)
        pool = np.lexsort((tie_break, -scores))[:80]
        gains = positive_clicks(topic, topics[pool], quality[pool])
        for name, samples in rows.items():
            start = perf_counter_ns()
            if name == "historical_ctr":
                policy_scores = ctr[pool]
            else:
                x = rank_features(scores[pool], quality[pool], counts[pool])
                policy_scores = model.booster_.predict(x, num_threads=1)
            positions = ordered(policy_scores, pool)[:k]
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            winners = pool[positions]
            samples.append((expected_ndcg(gains, positions, k), np.mean(winners >= warm), elapsed_ms))
            if request_id == 0:
                example[name] = [int(i) for i in winners]
    metrics = {}
    for name, samples in rows.items():
        ndcg, cold, latency = np.array(samples).T
        metrics[name] = {"expected_ndcg_at_k": round(float(ndcg.mean()), 4),
                         "cold_share_at_k": round(float(cold.mean()), 4),
                         "rank_p95_ms": round(float(np.percentile(latency, 95)), 4)}
    return {"seed": seed, "requests": requests, "k": k, "cold_ids_start_at": warm,
            "metrics": metrics, "first_request_top_ids": example}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    if args.seed < 0 or args.requests < 1 or not 1 <= args.k <= 40:
        parser.error("use seed >= 0, requests >= 1 and k in [1, 40]")
    print(json.dumps(replay(args.seed, args.requests, args.k), indent=2))
