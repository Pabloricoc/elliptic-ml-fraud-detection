"""Rank one completed step with the frozen S2 ensemble and explain its queue."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .inference import FrozenSeedAverage, mean_member_scores
from .ingestion import EllipticDataset
from .model_evaluation import ranked_batch_scores
from .model_features import build_feature_set
from .schema import FEATURE_COLUMNS, DatasetError

# Predictors never use the time step. A single completed step is placed at an
# arbitrary valid step so the registered per-step feature builder can run.
BATCH_STEP = 1


@dataclass(frozen=True)
class TriageResult:
    """Ranked step, plus log-odds explanations for the queued transactions."""

    ranked: pd.DataFrame
    contributions: pd.DataFrame | None
    base: pd.Series | None
    residual: float | None

    @property
    def queue(self) -> pd.DataFrame:
        queued = self.ranked.loc[self.ranked["in_review_queue"]]
        return queued.sort_values("review_rank")


def triage_step(
    ensemble: FrozenSeedAverage,
    transaction_ids: list[str],
    values: np.ndarray,
    edges: pd.DataFrame,
    *,
    budget: int,
    explain: bool = True,
) -> TriageResult:
    """Score, rank and optionally explain one completed step of transactions.

    ``values`` holds the 165 anonymous release columns in file order for each
    transaction. The batch must be one complete step: every funding edge
    connects two supplied transactions.
    """
    if values.shape != (len(transaction_ids), len(FEATURE_COLUMNS)):
        raise DatasetError("Each transaction needs the 165 anonymous release values.")
    if not np.isfinite(values).all():
        raise DatasetError("Anonymous release values must be finite numbers.")
    if budget < 1:
        raise DatasetError("Review budget must be positive.")
    transactions = pd.DataFrame(values, columns=list(FEATURE_COLUMNS))
    transactions.insert(0, "time_step", BATCH_STEP)
    transactions.insert(0, "tx_id", pd.array(transaction_ids, dtype="string"))
    known = set(transaction_ids)
    if (
        not edges["source_id"].isin(known).all()
        or not edges["target_id"].isin(known).all()
    ):
        raise DatasetError("Every funding edge must connect two supplied transactions.")
    dataset = EllipticDataset(transactions, edges.astype("string"))
    features, steps = build_feature_set(
        dataset, ensemble.feature_set, BATCH_STEP, BATCH_STEP
    )
    scores = mean_member_scores(ensemble.members, features)
    ranked = ranked_batch_scores(
        steps, scores, ensemble.seeds[0], budget, ensemble.threshold
    )
    if not explain:
        return TriageResult(ranked, None, None, None)
    # SHAP imports matplotlib, which needs a writable config directory. Import
    # it only when explanations are requested, so scoring never depends on it.
    from .explanations import explain_seed_average

    queued = ranked.index[ranked["in_review_queue"]]
    contributions, base, residual = explain_seed_average(
        tuple(member.pipeline for member in ensemble.members), features.loc[queued]
    )
    return TriageResult(ranked, contributions, base, residual)


def top_contributions(row: pd.Series, count: int = 5) -> list[tuple[str, float]]:
    """Return the largest absolute signed contributions, largest first."""
    ordered = row.reindex(row.abs().sort_values(ascending=False, kind="stable").index)
    return [(str(name), float(value)) for name, value in ordered.head(count).items()]
