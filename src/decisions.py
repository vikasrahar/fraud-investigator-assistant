"""Turns a fraud score into approve, review or block, using money."""
import numpy as np


def decide(scores, amounts, review_at, block_at, max_reviews):
    """Reviewers have limited time, so the cases with the most money at risk go first."""
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    actions = np.full(len(scores), "approve", dtype=object)
    actions[scores >= block_at] = "block"
    waiting = np.where((scores >= review_at) & (scores < block_at))[0]
    order = np.argsort(-(scores[waiting] * amounts[waiting]), kind="stable")
    actions[waiting[order][:max_reviews]] = "review"
    return actions


def total_cost(actions, labels, amounts, costs):
    labels = np.asarray(labels)
    amounts = np.asarray(amounts, dtype=float)
    missed = amounts[(actions == "approve") & (labels == 1)].sum()
    slipped = amounts[(actions == "review") & (labels == 1)].sum() * (1 - costs["review_catch_rate"])
    reviews = (actions == "review").sum() * costs["review_cost"]
    wrong_blocks = ((actions == "block") & (labels == 0)).sum() * costs["wrong_block_cost"]
    return float(missed + slipped + reviews + wrong_blocks)


def best_thresholds(scores, labels, amounts, costs):
    """Try many pairs of lines on validation data and keep the cheapest."""
    max_reviews = int(len(scores) * costs["max_review_share"])
    points = np.unique(np.concatenate([np.quantile(scores, [0.9, 0.97, 0.99, 0.995, 0.999]),
                                       [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97]]))
    best = None
    for review_at in points:
        for block_at in points[points >= review_at]:
            actions = decide(scores, amounts, review_at, block_at, max_reviews)
            cost = total_cost(actions, labels, amounts, costs)
            if best is None or cost < best[0]:
                best = (cost, float(review_at), float(block_at))
    return best[1], best[2]
