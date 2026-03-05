"""
Flask web application for the Tournament Planner.
Run with: python app.py
Then open http://localhost:5000
"""

import os
import sys
import json
import time

# Ensure imports work regardless of CWD
_dir = os.path.dirname(os.path.abspath(__file__))
if _dir not in sys.path:
    sys.path.insert(0, _dir)

from flask import Flask, render_template, request, jsonify, send_from_directory

from models import (
    Account, Fight, TournamentState, FinalScenario,
    create_default_accounts, is_fight_forbidden, is_fight_discouraged,
    classify_final,
)
from optimizer import (
    compute_optimal_probabilities, get_fight_recommendations,
    state_from_accounts, cat_name, clear_cache, run_monte_carlo,
)

app = Flask(__name__, template_folder=os.path.join(_dir, "templates"), static_folder=os.path.join(_dir, "static"))
SAVE_DIR = os.path.join(_dir, "saves")
os.makedirs(SAVE_DIR, exist_ok=True)

# Global tournament state
tournament: TournamentState = None


def init_tournament(owners=None, brokers=None, counts=None):
    global tournament
    tournament = TournamentState()
    if owners:
        tournament.owners = owners
    if brokers:
        tournament.brokers = brokers
    tournament.all_accounts = create_default_accounts(tournament.owners, tournament.brokers, counts)
    tournament.alive_accounts = list(tournament.all_accounts)
    tournament.eliminated_accounts = []
    tournament.fight_history = []
    tournament.current_round = 1
    tournament.round_3_started = False
    tournament.round_3_repechage_done = False
    tournament.repechaged_account = None
    tournament.fought_this_round = []
    tournament.round_3_champion_id = None
    clear_cache()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/init", methods=["POST"])
def api_init():
    """Initialize a new tournament."""
    data = request.json or {}
    owners = data.get("owners", ["sofian", "shanna"])
    brokers = data.get("brokers", ["topstep", "mff"])
    counts = None
    if "counts" in data:
        counts = {}
        for key, val in data["counts"].items():
            parts = key.split(",")
            counts[(parts[0], parts[1])] = val

    init_tournament(owners, brokers, counts)

    # Apply custom names if provided
    custom_names = data.get("names")  # dict of account_id -> name
    if custom_names:
        for acc_list in [tournament.all_accounts, tournament.alive_accounts]:
            for acc in acc_list:
                if acc.id in custom_names:
                    acc.name = custom_names[acc.id]

    return jsonify({"status": "ok", "state": get_state_response()})


@app.route("/api/state", methods=["GET"])
def api_state():
    """Get current tournament state."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})
    return jsonify({"status": "ok", "state": get_state_response()})


def get_available_accounts():
    """
    Get accounts available for fighting in the current round.
    - Round 1 & 2: alive accounts that have NOT yet fought this round.
    - Round 3: in chain mode, handled differently.
    """
    if tournament.current_round <= 2:
        return [a for a in tournament.alive_accounts if a.id not in tournament.fought_this_round]
    else:
        # Round 3: all alive accounts are available (chain mode)
        return list(tournament.alive_accounts)


@app.route("/api/recommendations", methods=["GET"])
def api_recommendations():
    """Get fight recommendations for current state."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})

    available = get_available_accounts()

    # For optimizer, use only available accounts (not yet fought this round)
    state = state_from_accounts(available, tournament.owners, tournament.brokers)
    recs = get_fight_recommendations(state)

    # Map category indices back to actual available account suggestions
    result = []
    for rec in recs:
        ci, cj = rec['fight']
        cat_i_name = cat_name(ci, tournament.owners, tournament.brokers)
        cat_j_name = cat_name(cj, tournament.owners, tournament.brokers)

        # Find accounts for these categories among AVAILABLE accounts only
        accs_i = [a for a in available
                  if a.owner == tournament.owners[ci // 2] and a.broker == tournament.brokers[ci % 2]]
        accs_j = [a for a in available
                  if a.owner == tournament.owners[cj // 2] and a.broker == tournament.brokers[cj % 2]]

        result.append({
            'cat_i': ci,
            'cat_j': cj,
            'cat_i_name': cat_i_name,
            'cat_j_name': cat_j_name,
            'accounts_i': [a.to_dict() for a in accs_i],
            'accounts_j': [a.to_dict() for a in accs_j],
            'probabilities': {k: round(v * 100, 2) for k, v in rec['probabilities'].items()},
            'good_total': round(rec['good_total'] * 100, 2),
            'is_discouraged': rec['is_discouraged'],
            'score': rec['score'],
        })

    return jsonify({"status": "ok", "recommendations": result})


@app.route("/api/fight", methods=["POST"])
def api_fight():
    """Record a fight result."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})

    data = request.json
    winner_id = data.get("winner_id")
    loser_id = data.get("loser_id")

    winner = next((a for a in tournament.alive_accounts if a.id == winner_id), None)
    loser = next((a for a in tournament.alive_accounts if a.id == loser_id), None)

    if not winner or not loser:
        return jsonify({"status": "error", "message": "Account not found among alive accounts"})

    if is_fight_forbidden(winner, loser):
        return jsonify({"status": "error", "message": "This fight is forbidden (same owner + same broker)"})

    # In Round 1 & 2, check accounts haven't already fought this round
    if tournament.current_round <= 2:
        if winner_id in tournament.fought_this_round or loser_id in tournament.fought_this_round:
            return jsonify({"status": "error", "message": "This account has already fought this round"})

    # Record the fight
    fight = Fight(
        round_num=tournament.current_round,
        account_a=winner,
        account_b=loser,
        winner=winner,
        loser=loser,
    )
    tournament.fight_history.append(fight)
    tournament.alive_accounts = [a for a in tournament.alive_accounts if a.id != loser_id]
    tournament.eliminated_accounts.append(loser)

    if tournament.current_round <= 2:
        # Mark both as having fought this round (winner advances, loser eliminated)
        tournament.fought_this_round.append(winner_id)
        tournament.fought_this_round.append(loser_id)

        # Check if all available accounts have fought => advance to next round
        available_left = [a for a in tournament.alive_accounts if a.id not in tournament.fought_this_round]
        if len(available_left) == 0:
            # All accounts have fought this round, advance
            if tournament.current_round == 1:
                tournament.current_round = 2
            elif tournament.current_round == 2:
                tournament.current_round = 3
            # Reset fought tracking for the new round
            tournament.fought_this_round = []
    else:
        # Round 3: chain mode - winner becomes the champion
        tournament.round_3_champion_id = winner_id

    clear_cache()
    return jsonify({"status": "ok", "state": get_state_response()})


@app.route("/api/repechage", methods=["POST"])
def api_repechage():
    """Repechage: bring back an eliminated account for Round 3."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})

    data = request.json
    account_id = data.get("account_id")

    acc = next((a for a in tournament.eliminated_accounts if a.id == account_id), None)
    if not acc:
        return jsonify({"status": "error", "message": "Account not found among eliminated accounts"})

    tournament.alive_accounts.append(acc)
    tournament.eliminated_accounts = [a for a in tournament.eliminated_accounts if a.id != account_id]
    tournament.repechaged_account = acc
    tournament.round_3_repechage_done = True
    clear_cache()

    return jsonify({"status": "ok", "state": get_state_response()})


@app.route("/api/skip_repechage", methods=["POST"])
def api_skip_repechage():
    """Skip repechage for Round 3."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})

    tournament.round_3_repechage_done = True
    return jsonify({"status": "ok", "state": get_state_response()})


@app.route("/api/save", methods=["POST"])
def api_save():
    """Save tournament state to a file."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})

    data = request.json or {}
    name = data.get("name", f"tournament_{int(time.time())}")
    name = "".join(c for c in name if c.isalnum() or c in "-_ ").strip()
    if not name:
        name = f"tournament_{int(time.time())}"

    filepath = os.path.join(SAVE_DIR, f"{name}.json")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(tournament.to_json())

    return jsonify({"status": "ok", "filename": f"{name}.json"})


@app.route("/api/load", methods=["POST"])
def api_load():
    """Load tournament state from a file."""
    global tournament
    data = request.json
    filename = data.get("filename")

    filepath = os.path.join(SAVE_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"status": "error", "message": "File not found"})

    with open(filepath, "r", encoding="utf-8") as f:
        tournament = TournamentState.from_json(f.read())

    clear_cache()
    return jsonify({"status": "ok", "state": get_state_response()})


@app.route("/api/saves", methods=["GET"])
def api_saves():
    """List saved tournaments."""
    files = []
    for f in os.listdir(SAVE_DIR):
        if f.endswith(".json"):
            path = os.path.join(SAVE_DIR, f)
            files.append({
                "filename": f,
                "modified": os.path.getmtime(path),
            })
    files.sort(key=lambda x: x["modified"], reverse=True)
    return jsonify({"status": "ok", "saves": files})


@app.route("/api/rename_account", methods=["POST"])
def api_rename_account():
    """Rename an account."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})

    data = request.json
    account_id = data.get("account_id")
    new_name = data.get("new_name")

    for acc_list in [tournament.all_accounts, tournament.alive_accounts, tournament.eliminated_accounts]:
        for acc in acc_list:
            if acc.id == account_id:
                acc.name = new_name

    return jsonify({"status": "ok", "state": get_state_response()})


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    """Run Monte Carlo simulations from current tournament state."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})

    data = request.json or {}
    n = min(int(data.get("n_simulations", 5000)), 50000)
    do_repechage = data.get("do_repechage", True)
    repechage_at = int(data.get("repechage_at", 5))

    # Current alive state
    alive_state = state_from_accounts(tournament.alive_accounts, tournament.owners, tournament.brokers)

    # Eliminated pool by category
    elim = [0, 0, 0, 0]
    for acc in tournament.eliminated_accounts:
        oi = tournament.owners.index(acc.owner)
        bi = tournament.brokers.index(acc.broker)
        elim[oi * 2 + bi] += 1

    result = run_monte_carlo(
        start_state=alive_state,
        eliminated_cats=tuple(elim),
        n_simulations=n,
        do_repechage=do_repechage,
        repechage_at=repechage_at,
    )
    result["owners"] = tournament.owners
    result["brokers"] = tournament.brokers
    return jsonify({"status": "ok", "result": result})


@app.route("/api/advance_round", methods=["POST"])
def api_advance_round():
    """Manually advance to the next round."""
    if tournament is None:
        return jsonify({"status": "no_tournament"})

    if tournament.current_round < 3:
        tournament.current_round += 1
        tournament.fought_this_round = []
        clear_cache()
    return jsonify({"status": "ok", "state": get_state_response()})


def get_state_response() -> dict:
    """Build the state response dict."""
    state_tuple = state_from_accounts(tournament.alive_accounts, tournament.owners, tournament.brokers)

    # Get current optimal probabilities
    probs = compute_optimal_probabilities(state_tuple)

    # Category counts
    cat_counts = {}
    for i in range(4):
        cn = cat_name(i, tournament.owners, tournament.brokers)
        cat_counts[cn] = state_tuple[i]

    # Determine tournament phase
    alive_count = len(tournament.alive_accounts)
    is_finished = alive_count <= 2

    final_scenario = None
    if alive_count == 2:
        a, b = tournament.alive_accounts[0], tournament.alive_accounts[1]
        sc = classify_final(a, b, tournament.owners)
        final_scenario = sc.value

    return {
        "owners": tournament.owners,
        "brokers": tournament.brokers,
        "alive_accounts": [a.to_dict() for a in tournament.alive_accounts],
        "eliminated_accounts": [a.to_dict() for a in tournament.eliminated_accounts],
        "fight_history": [f.to_dict() for f in tournament.fight_history],
        "current_round": tournament.current_round,
        "round_3_started": tournament.round_3_started,
        "round_3_repechage_done": tournament.round_3_repechage_done,
        "repechaged_account": tournament.repechaged_account.to_dict() if tournament.repechaged_account else None,
        "category_counts": cat_counts,
        "state_tuple": list(state_tuple),
        "optimal_probabilities": {k: round(v * 100, 2) for k, v in probs.items()},
        "alive_count": alive_count,
        "is_finished": is_finished,
        "final_scenario": final_scenario,
        "fought_this_round": tournament.fought_this_round,
        "round_3_champion_id": tournament.round_3_champion_id,
        "available_count": len(get_available_accounts()) if not is_finished else 0,
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 60)
    print("  Tournament Planner")
    print(f"  Open http://localhost:{port} in your browser")
    print("=" * 60)
    app.run(host="0.0.0.0", port=port)
