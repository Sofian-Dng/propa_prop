"""
Models for the trading account tournament.
Each account has an owner and a broker.
The tournament eliminates accounts through 1v1 fights (50/50 coin flip).
"""

from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum
import json


@dataclass
class Account:
    id: str          # e.g. "C1", "C2", ...
    name: str        # display name, e.g. "#1 so tt"
    owner: str       # e.g. "sofian", "shanna"
    broker: str      # e.g. "topstep", "mff"

    def category(self) -> str:
        return f"{self.owner}_{self.broker}"

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "owner": self.owner, "broker": self.broker}

    @staticmethod
    def from_dict(d: dict) -> "Account":
        return Account(id=d["id"], name=d["name"], owner=d["owner"], broker=d["broker"])


@dataclass
class Fight:
    round_num: int
    account_a: Account
    account_b: Account
    winner: Optional[Account] = None
    loser: Optional[Account] = None

    def to_dict(self) -> dict:
        d = {
            "round_num": self.round_num,
            "account_a": self.account_a.to_dict(),
            "account_b": self.account_b.to_dict(),
        }
        if self.winner:
            d["winner"] = self.winner.to_dict()
        if self.loser:
            d["loser"] = self.loser.to_dict()
        return d

    @staticmethod
    def from_dict(d: dict) -> "Fight":
        f = Fight(
            round_num=d["round_num"],
            account_a=Account.from_dict(d["account_a"]),
            account_b=Account.from_dict(d["account_b"]),
        )
        if "winner" in d and d["winner"]:
            f.winner = Account.from_dict(d["winner"])
        if "loser" in d and d["loser"]:
            f.loser = Account.from_dict(d["loser"])
        return f


class FinalScenario(Enum):
    """Classification of the final 2 accounts."""
    SCENARIO_1 = "scenario_1"   # same owner, topstep vs mff (sofian)
    SCENARIO_2 = "scenario_2"   # same owner, topstep vs mff (shanna)
    SCENARIO_3 = "scenario_3"   # cross owner, topstep vs mff
    UNDESIRABLE = "undesirable"  # same broker, different owner (topstep vs topstep or mff vs mff)
    FORBIDDEN = "forbidden"      # same owner AND same broker


def classify_final(a: Account, b: Account, owners: list) -> FinalScenario:
    """Classify the final pair of accounts into a scenario."""
    same_owner = a.owner == b.owner
    same_broker = a.broker == b.broker

    if same_owner and same_broker:
        return FinalScenario.FORBIDDEN

    if same_owner and not same_broker:
        # topstep vs mff for same owner
        # Scenario 1 if owner is the first owner (sofian by default), else Scenario 2
        if a.owner == owners[0]:
            return FinalScenario.SCENARIO_1
        else:
            return FinalScenario.SCENARIO_2

    if not same_owner and not same_broker:
        return FinalScenario.SCENARIO_3

    # different owner, same broker => undesirable
    return FinalScenario.UNDESIRABLE


def is_fight_forbidden(a: Account, b: Account) -> bool:
    """Check if a fight is strictly forbidden (same owner AND same broker)."""
    return a.owner == b.owner and a.broker == b.broker


def is_fight_discouraged(a: Account, b: Account) -> bool:
    """Check if a fight is discouraged (different owner, same broker)."""
    return a.owner != b.owner and a.broker == b.broker


@dataclass
class TournamentState:
    """Full state of a tournament, serializable for save/load."""
    owners: List[str] = field(default_factory=lambda: ["sofian", "shanna"])
    brokers: List[str] = field(default_factory=lambda: ["topstep", "mff"])
    all_accounts: List[Account] = field(default_factory=list)
    alive_accounts: List[Account] = field(default_factory=list)
    eliminated_accounts: List[Account] = field(default_factory=list)
    fight_history: List[Fight] = field(default_factory=list)
    current_round: int = 1
    round_3_started: bool = False
    round_3_repechage_done: bool = False
    repechaged_account: Optional[Account] = None
    # IDs of accounts that have already fought in the current round (R1/R2 only)
    fought_this_round: List[str] = field(default_factory=list)
    # In Round 3 chain mode, the current "champion" account ID
    round_3_champion_id: Optional[str] = None
    # How many fights per round target
    round_1_target_survivors: int = 10  # 20 -> 10
    round_2_target_survivors: int = 5   # 10 -> 5

    def to_dict(self) -> dict:
        return {
            "owners": self.owners,
            "brokers": self.brokers,
            "all_accounts": [a.to_dict() for a in self.all_accounts],
            "alive_accounts": [a.to_dict() for a in self.alive_accounts],
            "eliminated_accounts": [a.to_dict() for a in self.eliminated_accounts],
            "fight_history": [f.to_dict() for f in self.fight_history],
            "current_round": self.current_round,
            "round_3_started": self.round_3_started,
            "round_3_repechage_done": self.round_3_repechage_done,
            "repechaged_account": self.repechaged_account.to_dict() if self.repechaged_account else None,
            "fought_this_round": self.fought_this_round,
            "round_3_champion_id": self.round_3_champion_id,
            "round_1_target_survivors": self.round_1_target_survivors,
            "round_2_target_survivors": self.round_2_target_survivors,
        }

    @staticmethod
    def from_dict(d: dict) -> "TournamentState":
        ts = TournamentState()
        ts.owners = d.get("owners", ["sofian", "shanna"])
        ts.brokers = d.get("brokers", ["topstep", "mff"])
        ts.all_accounts = [Account.from_dict(a) for a in d.get("all_accounts", [])]
        ts.alive_accounts = [Account.from_dict(a) for a in d.get("alive_accounts", [])]
        ts.eliminated_accounts = [Account.from_dict(a) for a in d.get("eliminated_accounts", [])]
        ts.fight_history = [Fight.from_dict(f) for f in d.get("fight_history", [])]
        ts.current_round = d.get("current_round", 1)
        ts.round_3_started = d.get("round_3_started", False)
        ts.round_3_repechage_done = d.get("round_3_repechage_done", False)
        ts.repechaged_account = Account.from_dict(d["repechaged_account"]) if d.get("repechaged_account") else None
        ts.fought_this_round = d.get("fought_this_round", [])
        ts.round_3_champion_id = d.get("round_3_champion_id", None)
        ts.round_1_target_survivors = d.get("round_1_target_survivors", 10)
        ts.round_2_target_survivors = d.get("round_2_target_survivors", 5)
        return ts

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @staticmethod
    def from_json(s: str) -> "TournamentState":
        return TournamentState.from_dict(json.loads(s))


def create_default_accounts(owners=None, brokers=None, counts=None) -> List[Account]:
    """
    Create the default 20 accounts.
    counts is a dict like {("sofian","topstep"): 6, ("sofian","mff"): 6, ...}
    """
    if owners is None:
        owners = ["sofian", "shanna"]
    if brokers is None:
        brokers = ["topstep", "mff"]
    if counts is None:
        counts = {
            (owners[0], brokers[0]): 6,
            (owners[0], brokers[1]): 6,
            (owners[1], brokers[0]): 4,
            (owners[1], brokers[1]): 4,
        }

    accounts = []
    idx = 1
    for owner in owners:
        for broker in brokers:
            n = counts.get((owner, broker), 0)
            for i in range(1, n + 1):
                acc = Account(
                    id=f"C{idx}",
                    name=f"#{i} {owner[:2]} {broker[:2]}",
                    owner=owner,
                    broker=broker,
                )
                accounts.append(acc)
                idx += 1
    return accounts
