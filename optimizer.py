"""
Optimizer for the tournament.

State representation:
  We represent the alive accounts as a tuple of counts per category:
  (count_owner0_broker0, count_owner0_broker1, count_owner1_broker0, count_owner1_broker1)
  e.g. (6, 6, 4, 4) for the initial 20 accounts.

  Categories:
    0 = owners[0] + brokers[0]  (e.g. sofian topstep)
    1 = owners[0] + brokers[1]  (e.g. sofian mff)
    2 = owners[1] + brokers[0]  (e.g. shanna topstep)
    3 = owners[1] + brokers[1]  (e.g. shanna mff)

Transition:
  A fight between category i and category j (i != j) has 2 outcomes:
    - i wins (j loses): counts[j] -= 1, probability 0.5
    - j wins (i loses): counts[i] -= 1, probability 0.5

Terminal state:
  When total count == 2, we classify the final pair.

The algorithm uses dynamic programming with memoization.
At each state, we try all valid fights and choose the one that maximizes
the weighted score of scenario probabilities.

Scoring: we use a lexicographic priority:
  maximize P(scenario_1), then P(scenario_2), then P(scenario_3)
  This is implemented as: score = 1000*P(s1) + 100*P(s2) + 10*P(s3)
"""

from functools import lru_cache
from typing import Dict, List, Tuple, Optional
from itertools import combinations


# Category indices
CAT_O0_B0 = 0  # owner0, broker0 (e.g. sofian topstep)
CAT_O0_B1 = 1  # owner0, broker1 (e.g. sofian mff)
CAT_O1_B0 = 2  # owner1, broker0 (e.g. shanna topstep)
CAT_O1_B1 = 3  # owner1, broker1 (e.g. shanna mff)


def classify_final_pair(cat_i: int, cat_j: int) -> str:
    """
    Given two category indices of the final 2 accounts, classify the scenario.
    Returns: 'S1', 'S2', 'S3', 'undesirable', or 'forbidden'
    """
    # Same category = forbidden
    if cat_i == cat_j:
        return 'forbidden'

    pair = frozenset([cat_i, cat_j])

    # S1: owner0 topstep vs owner0 mff (cat 0 vs cat 1)
    if pair == frozenset([CAT_O0_B0, CAT_O0_B1]):
        return 'S1'

    # S2: owner1 topstep vs owner1 mff (cat 2 vs cat 3)
    if pair == frozenset([CAT_O1_B0, CAT_O1_B1]):
        return 'S2'

    # S3: cross owner, different broker
    # owner0 topstep vs owner1 mff (cat 0 vs cat 3)
    # owner0 mff vs owner1 topstep (cat 1 vs cat 2)
    if pair == frozenset([CAT_O0_B0, CAT_O1_B1]) or pair == frozenset([CAT_O0_B1, CAT_O1_B0]):
        return 'S3'

    # Undesirable: same broker, different owner
    # cat 0 vs cat 2 (both broker0), cat 1 vs cat 3 (both broker1)
    if pair == frozenset([CAT_O0_B0, CAT_O1_B0]) or pair == frozenset([CAT_O0_B1, CAT_O1_B1]):
        return 'undesirable'

    return 'forbidden'


def get_valid_fights(state: Tuple[int, int, int, int]) -> List[Tuple[int, int]]:
    """
    Get all valid fight pairs (cat_i, cat_j) for the given state.
    Forbidden: same category vs same category (cat_i == cat_j).
    A fight between cat_i and cat_j requires both counts > 0.
    """
    fights = []
    for i in range(4):
        for j in range(i + 1, 4):
            if state[i] > 0 and state[j] > 0:
                fights.append((i, j))
    return fights


def is_fight_between_same_broker(i: int, j: int) -> bool:
    """Check if fight is between same broker (discouraged)."""
    # broker0: cats 0, 2. broker1: cats 1, 3
    broker_i = i % 2  # 0->0, 1->1, 2->0, 3->1
    broker_j = j % 2
    return broker_i == broker_j


# Memoization cache for optimal probabilities
_cache: Dict[Tuple[int, int, int, int], Dict[str, float]] = {}


def compute_optimal_probabilities(state: Tuple[int, int, int, int]) -> Dict[str, float]:
    """
    Compute the optimal probability distribution over final scenarios
    when playing optimally from the given state.

    Returns dict with keys 'S1', 'S2', 'S3', 'undesirable', 'forbidden'
    and values being probabilities summing to 1.
    """
    if state in _cache:
        return _cache[state]

    total = sum(state)

    # Terminal: exactly 2 accounts left
    if total == 2:
        result = {'S1': 0.0, 'S2': 0.0, 'S3': 0.0, 'undesirable': 0.0, 'forbidden': 0.0}
        # Find which categories have accounts
        cats_with_accounts = []
        for i in range(4):
            for _ in range(state[i]):
                cats_with_accounts.append(i)

        if len(cats_with_accounts) == 2:
            scenario = classify_final_pair(cats_with_accounts[0], cats_with_accounts[1])
            result[scenario] = 1.0

        _cache[state] = result
        return result

    # If only 1 account left or 0, this shouldn't happen in normal flow
    if total <= 1:
        result = {'S1': 0.0, 'S2': 0.0, 'S3': 0.0, 'undesirable': 0.0, 'forbidden': 1.0}
        _cache[state] = result
        return result

    fights = get_valid_fights(state)

    if not fights:
        # No valid fights possible (all accounts are same category) => forbidden
        result = {'S1': 0.0, 'S2': 0.0, 'S3': 0.0, 'undesirable': 0.0, 'forbidden': 1.0}
        _cache[state] = result
        return result

    best_score = -1.0
    best_probs = None

    for (i, j) in fights:
        # Outcome 1: i wins (j loses) with prob 0.5
        state_i_wins = list(state)
        state_i_wins[j] -= 1
        probs_i_wins = compute_optimal_probabilities(tuple(state_i_wins))

        # Outcome 2: j wins (i loses) with prob 0.5
        state_j_wins = list(state)
        state_j_wins[i] -= 1
        probs_j_wins = compute_optimal_probabilities(tuple(state_j_wins))

        # Combined probabilities
        combined = {}
        for key in ['S1', 'S2', 'S3', 'undesirable', 'forbidden']:
            combined[key] = 0.5 * probs_i_wins[key] + 0.5 * probs_j_wins[key]

        # Score: lexicographic priority S1 > S2 > S3
        score = 1000.0 * combined['S1'] + 100.0 * combined['S2'] + 10.0 * combined['S3']

        # Small penalty for discouraged fights (tiebreaker only)
        if is_fight_between_same_broker(i, j):
            score -= 0.001

        if score > best_score:
            best_score = score
            best_probs = combined

    _cache[state] = best_probs
    return best_probs


def get_fight_recommendations(state: Tuple[int, int, int, int]) -> List[dict]:
    """
    For the given state, compute and return all possible fights ranked by quality.
    Each entry has: fight (i,j), combined probabilities, score, is_discouraged.
    """
    fights = get_valid_fights(state)
    recommendations = []

    for (i, j) in fights:
        state_i_wins = list(state)
        state_i_wins[j] -= 1
        probs_i_wins = compute_optimal_probabilities(tuple(state_i_wins))

        state_j_wins = list(state)
        state_j_wins[i] -= 1
        probs_j_wins = compute_optimal_probabilities(tuple(state_j_wins))

        combined = {}
        for key in ['S1', 'S2', 'S3', 'undesirable', 'forbidden']:
            combined[key] = 0.5 * probs_i_wins[key] + 0.5 * probs_j_wins[key]

        score = 1000.0 * combined['S1'] + 100.0 * combined['S2'] + 10.0 * combined['S3']
        discouraged = is_fight_between_same_broker(i, j)
        if discouraged:
            score -= 0.001

        recommendations.append({
            'fight': (i, j),
            'probabilities': combined,
            'score': score,
            'is_discouraged': discouraged,
            'good_total': combined['S1'] + combined['S2'] + combined['S3'],
        })

    recommendations.sort(key=lambda x: x['score'], reverse=True)
    return recommendations


def get_best_fight(state: Tuple[int, int, int, int]) -> Optional[Tuple[int, int]]:
    """Get the optimal fight (category pair) for a given state."""
    recs = get_fight_recommendations(state)
    if not recs:
        return None
    return recs[0]['fight']


def clear_cache():
    """Clear the memoization cache."""
    _cache.clear()


# ===== Monte Carlo Simulation =====

import random

def simulate_one_tournament(
    start_state: Tuple[int, int, int, int],
    eliminated_cats: Tuple[int, int, int, int],
    do_repechage: bool = True,
    repechage_at: int = 5,
) -> str:
    """
    Simulate one complete tournament from start_state to 2 accounts.

    Args:
        start_state: current category counts of alive accounts
        eliminated_cats: category counts of eliminated accounts (for repechage pool)
        do_repechage: whether to repechage when reaching repechage_at accounts
        repechage_at: trigger repechage when this many accounts remain

    Returns:
        scenario string: 'S1', 'S2', 'S3', 'undesirable', or 'forbidden'
    """
    state = list(start_state)
    elim = list(eliminated_cats)
    total = sum(state)
    repechage_done = False

    while total > 2:
        state_t = tuple(state)

        # Check for repechage trigger
        if do_repechage and not repechage_done and total == repechage_at:
            # Repechage: pick from least-represented categories (never the most predominant)
            # Find the most predominant category among alive
            max_count = max(state)
            predominant_cats = [i for i in range(4) if state[i] == max_count]

            # Eligible categories for repechage: not predominant AND has eliminated accounts
            eligible = [i for i in range(4) if i not in predominant_cats and elim[i] > 0]

            if eligible:
                chosen_cat = random.choice(eligible)
                state[chosen_cat] += 1
                elim[chosen_cat] -= 1
                total += 1
                repechage_done = True
                state_t = tuple(state)

        # Get optimal fight
        best_fight = get_best_fight(state_t)
        if best_fight is None:
            # No valid fight possible
            break

        i, j = best_fight

        # Random outcome: 50/50
        if random.random() < 0.5:
            # i wins, j loses
            state[j] -= 1
            elim[j] += 1
        else:
            # j wins, i loses
            state[i] -= 1
            elim[i] += 1

        total = sum(state)

    # Classify final pair
    if total == 2:
        cats_left = []
        for c in range(4):
            for _ in range(state[c]):
                cats_left.append(c)
        if len(cats_left) == 2:
            return classify_final_pair(cats_left[0], cats_left[1])

    return 'forbidden'


def run_monte_carlo(
    start_state: Tuple[int, int, int, int],
    eliminated_cats: Tuple[int, int, int, int],
    n_simulations: int = 5000,
    do_repechage: bool = True,
    repechage_at: int = 5,
) -> dict:
    """
    Run N Monte Carlo simulations and return scenario statistics.

    Returns dict with:
        - counts: {scenario: count}
        - percentages: {scenario: percentage}
        - n: total simulations
    """
    counts = {'S1': 0, 'S2': 0, 'S3': 0, 'undesirable': 0, 'forbidden': 0}

    for _ in range(n_simulations):
        result = simulate_one_tournament(
            start_state, eliminated_cats, do_repechage, repechage_at
        )
        counts[result] += 1

    percentages = {k: round(v / n_simulations * 100, 2) for k, v in counts.items()}
    good_total = percentages['S1'] + percentages['S2'] + percentages['S3']

    return {
        'counts': counts,
        'percentages': percentages,
        'good_total': round(good_total, 2),
        'n_simulations': n_simulations,
    }


def state_from_accounts(accounts: list, owners: list, brokers: list) -> Tuple[int, int, int, int]:
    """
    Convert a list of Account objects to a state tuple.
    Categories:
      0 = owners[0] + brokers[0]
      1 = owners[0] + brokers[1]
      2 = owners[1] + brokers[0]
      3 = owners[1] + brokers[1]
    """
    counts = [0, 0, 0, 0]
    for acc in accounts:
        oi = owners.index(acc.owner)
        bi = brokers.index(acc.broker)
        cat = oi * 2 + bi
        counts[cat] += 1
    return tuple(counts)


CAT_NAMES = [
    "{owner0} {broker0}",
    "{owner0} {broker1}",
    "{owner1} {broker0}",
    "{owner1} {broker1}",
]


def cat_name(cat_idx: int, owners: list, brokers: list) -> str:
    """Human-readable category name."""
    owner = owners[cat_idx // 2]
    broker = brokers[cat_idx % 2]
    return f"{owner} {broker}"
