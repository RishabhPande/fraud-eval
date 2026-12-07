"""Leaderboard: submit a run, rank it against the other runs.

One detector's summary answers "how did I do". The question a team
actually asks next is "how do I compare": is the new model better
than the one in production, and is either of them better than the
keyword baseline in this repo? This module is the scoreboard for
that. Submit an ``EvaluationResults`` under a name, and the board
aggregates it into one row and ranks the rows.

Rates are pack averages, the same convention as
``EvaluationResults.summary()``, so each pack counts equally no
matter how many cases it holds. Cost per correct decision is pooled
across packs, also like the summary. Two honest caveats:

- The scores are self-reported runs. The board trusts that every
  entry ran the same packs through the public Evaluator; it cannot
  verify that, and a run over a subset of packs is not comparable
  to a run over all of them. Compare ``n_cases`` before the rates.
- v0.1.0 ships 20 cases. Small gaps between rows are noise, not
  signal, and the board does not pretend otherwise: it reports the
  numbers, not a winner's podium.

The default ranking is balanced accuracy. On any pack that holds
both fraud and benign cases, a detector that flags everything and
a detector that flags nothing both score 0.5 there, so neither
trick tops the board. Ranking by raw detection rate instead puts
the flag-everything detector first, which is exactly the failure
mode a fraud team cannot ship. Read the error rate alongside the scores: a detector
whose calls raise gets unflagged fallbacks, so its detection rate
is understated, not cheated upward.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass
class LeaderboardEntry:
    """One detector's aggregated scores over a submitted run."""

    name: str
    n_packs: int
    n_cases: int
    detection_rate: float
    false_positive_rate: float
    precision: float
    f1_score: float
    balanced_accuracy: float
    accuracy: float
    error_rate: float
    cost_per_correct_decision: float
    total_cost_usd: float
    avg_latency_ms: float

    @classmethod
    def from_results(cls, name: str, results) -> "LeaderboardEntry":
        """Aggregate an ``EvaluationResults`` into a leaderboard row.

        Rate metrics are averaged over the run's packs, matching
        ``EvaluationResults.summary()``. Cost per correct decision
        pools spend and correct calls across packs. Latency is the
        case-weighted mean of the per-pack averages.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        packs = list(results.pack_metrics)
        if not packs:
            raise ValueError("results must contain at least one evaluated pack")
        n_packs = len(packs)

        def pack_average(attr: str) -> float:
            return sum(getattr(m, attr) for m in packs) / n_packs

        total_cases = sum(m.n_cases for m in packs)
        total_errors = sum(m.n_errors for m in packs)
        total_cost = sum(m.total_cost_usd for m in packs)
        total_correct = sum(m.correct_decisions for m in packs)
        return cls(
            name=name,
            n_packs=n_packs,
            n_cases=total_cases,
            detection_rate=pack_average("detection_rate"),
            false_positive_rate=pack_average("false_positive_rate"),
            precision=pack_average("precision"),
            f1_score=pack_average("f1_score"),
            balanced_accuracy=pack_average("balanced_accuracy"),
            accuracy=pack_average("accuracy"),
            error_rate=total_errors / total_cases if total_cases else 0.0,
            cost_per_correct_decision=(
                total_cost / total_correct if total_correct else 0.0
            ),
            total_cost_usd=total_cost,
            avg_latency_ms=(
                sum(m.avg_latency_ms * m.n_cases for m in packs) / total_cases
                if total_cases else 0.0
            ),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "LeaderboardEntry":
        return cls(
            name=str(data["name"]),
            n_packs=int(data["n_packs"]),
            n_cases=int(data["n_cases"]),
            detection_rate=float(data["detection_rate"]),
            false_positive_rate=float(data["false_positive_rate"]),
            precision=float(data["precision"]),
            f1_score=float(data["f1_score"]),
            balanced_accuracy=float(data["balanced_accuracy"]),
            accuracy=float(data["accuracy"]),
            error_rate=float(data["error_rate"]),
            cost_per_correct_decision=float(data["cost_per_correct_decision"]),
            total_cost_usd=float(data["total_cost_usd"]),
            avg_latency_ms=float(data["avg_latency_ms"]),
        )

    def summary(self) -> str:
        return (
            f"[{self.name}] cases={self.n_cases} "
            f"detection_rate={self.detection_rate:.2f} "
            f"false_positive_rate={self.false_positive_rate:.2f} "
            f"precision={self.precision:.2f} "
            f"f1={self.f1_score:.2f} "
            f"balanced_accuracy={self.balanced_accuracy:.2f} "
            f"error_rate={self.error_rate:.2f} "
            f"cost_per_correct_decision=${self.cost_per_correct_decision:.4f}"
        )


_CRITERIA = {
    "balanced_accuracy": lambda entry: entry.balanced_accuracy,
    "f1": lambda entry: entry.f1_score,
    "detection": lambda entry: entry.detection_rate,
}


def rank_entries(entries, criterion: str = "balanced_accuracy") -> list[LeaderboardEntry]:
    """Rank entries best first under ``criterion``.

    Criteria: ``balanced_accuracy`` (default), ``f1``, and
    ``detection`` (raw catch rate, which ignores false alarms and
    is there so callers can see what it rewards). Ties go to the
    lower false-positive rate, then to the name, so the ranking
    is fully deterministic for a given set of entries.
    """
    try:
        score = _CRITERIA[criterion]
    except KeyError:
        raise ValueError(
            f"Unknown criterion {criterion!r}. Available: {sorted(_CRITERIA)}"
        ) from None
    return sorted(
        entries,
        key=lambda e: (-score(e), e.false_positive_rate, e.name),
    )


class Leaderboard:
    """A named collection of submitted runs, ranked on demand."""

    def __init__(self, entries=None):
        self._entries: dict[str, LeaderboardEntry] = {}
        for entry in entries or []:
            self._entries[entry.name] = entry

    def __len__(self) -> int:
        return len(self._entries)

    def submit(self, name: str, results) -> LeaderboardEntry:
        """Score ``results`` and put it on the board under ``name``.

        Submitting the same name again replaces the old entry, so
        a team can refresh its score after a model change without
        the stale run lingering next to the new one.
        """
        entry = LeaderboardEntry.from_results(name, results)
        self._entries[entry.name] = entry
        return entry

    def entries(self, criterion: str = "balanced_accuracy") -> list[LeaderboardEntry]:
        """All entries, best first under ``criterion``."""
        return rank_entries(list(self._entries.values()), criterion)

    def best(self, criterion: str = "balanced_accuracy"):
        """The top entry under ``criterion``, or None if the board is empty."""
        ranked = self.entries(criterion)
        return ranked[0] if ranked else None

    def to_markdown(self, criterion: str = "balanced_accuracy") -> str:
        """The board as a GitHub-flavored Markdown table, best first."""
        lines = [
            "| Rank | Detector | Cases | Detection | FPR | Precision | F1 "
            "| Balanced acc. | Errors | $/correct |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rank, entry in enumerate(self.entries(criterion), start=1):
            lines.append(
                f"| {rank} | {entry.name} | {entry.n_cases} "
                f"| {entry.detection_rate:.2f} | {entry.false_positive_rate:.2f} "
                f"| {entry.precision:.2f} | {entry.f1_score:.2f} "
                f"| {entry.balanced_accuracy:.2f} | {entry.error_rate:.2f} "
                f"| ${entry.cost_per_correct_decision:.4f} |"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"entries": [e.to_dict() for e in self.entries()]}

    @classmethod
    def from_dict(cls, data: dict) -> "Leaderboard":
        return cls([LeaderboardEntry.from_dict(d) for d in data["entries"]])

    def save(self, path) -> None:
        """Write the board to ``path`` as JSON, ranked best first."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
            fh.write("\n")

    @classmethod
    def load(cls, path) -> "Leaderboard":
        """Read a board written by :meth:`save` back in."""
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
