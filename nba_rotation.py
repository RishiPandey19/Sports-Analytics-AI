"""Estimate rotation losses from information available before a matchup."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

STATUS_PRIOR = {"Available": 0.0, "Probable": 0.15, "Questionable": 0.5, "Doubtful": 0.85, "Out": 1.0}
ROTATION = ("rotation_lost_minutes_diff", "rotation_lost_minutes_total", "rotation_impact_diff")


@dataclass
class RotationProjection:
    players: list
    roles: np.ndarray
    rates: np.ndarray
    risk: np.ndarray

    def replacements(self, preference: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        headroom = np.clip(40 - self.roles, 0, 12) * (1 - self.risk)
        weights = self.roles if preference is None else preference
        replacement = np.zeros(len(self.players))
        remaining = float(self.roles @ self.risk)
        while remaining > 1e-8 and headroom.sum() > 1e-8:
            available = headroom * weights
            added = np.minimum(headroom, remaining * available / available.sum())
            replacement += added
            headroom -= added
            remaining -= float(added.sum())
        return replacement, remaining


class RotationHistory:
    def __init__(self):
        self.teams = defaultdict(lambda: deque(maxlen=12))
        self.status_counts = defaultdict(lambda: [0, 0])

    def miss_probability(self, status: str) -> float:
        prior = STATUS_PRIOR[status]
        if status in {"Out", "Available"}:
            return prior
        missed, observations = self.status_counts[status]
        return (40 * prior + missed) / (40 + observations)

    def project(self, reports: pd.DataFrame | None, season: int, team: int) -> RotationProjection | None:
        if reports is None or reports.empty or not reports["current_status"].isin(STATUS_PRIOR).all():
            return None
        games = self.teams.get((season, team))
        if games is None or len(games) < 3:
            return None
        player_samples = defaultdict(list)
        for index, game in enumerate(games):
            weight = 0.88 ** (len(games) - index - 1)
            for player, minutes, game_score in game:
                player_samples[player].append((minutes, game_score, weight))
        active = {player for game in list(games)[-5:] for player, _, _ in game}
        risks = {}
        for row in reports.itertuples(index=False):
            risk = self.miss_probability(row.current_status)
            if risk and pd.isna(row.person_id):
                return None
            if pd.notna(row.person_id):
                risks[row.person_id] = max(risk, risks.get(row.person_id, 0))
        # A listed player with prior team minutes can belong to the rotation even after missing games.
        active.update(player for player, risk in risks.items() if risk and player in player_samples)
        if len(active) < 5:
            return None

        players = sorted(active)
        roles, rates = [], []
        for player in players:
            minutes, game_scores, weights = np.array(player_samples[player]).T
            weighted_minutes = float(minutes @ weights)
            roles.append(weighted_minutes / weights.sum())
            # Shrink per-minute Game Score toward 0.30 per minute over 180 prior minutes.
            rates.append((game_scores @ weights + 54) / (weighted_minutes + 180))
        roles = np.array(roles)
        rates = np.array(rates)
        roles *= 240 / roles.sum()
        risk = np.array([risks.get(player, 0) for player in players])
        return RotationProjection(players, roles, rates, risk)

    def estimate(self, reports: pd.DataFrame | None, season: int, team: int) -> tuple[float, float]:
        projection = self.project(reports, season, team)
        if projection is None:
            return np.nan, np.nan
        lost = projection.roles * projection.risk
        replacement, remaining = projection.replacements()
        lost_impact = float(lost @ projection.rates - replacement @ projection.rates - remaining * 0.20)
        return float(lost.sum()), lost_impact

    def observe(self, reports: pd.DataFrame | None, season: int, team: int, played: list) -> None:
        if not played:
            return
        history = self.teams[season, team]
        prior_players = {player for game in history for player, _, _ in game}
        current_players = {player for player, _, _ in played}
        if reports is not None:
            unique_reports = reports.dropna(subset=["person_id"]).drop_duplicates("person_id")
            for row in unique_reports.itertuples(index=False):
                if row.current_status in {"Probable", "Questionable", "Doubtful"} and row.person_id in prior_players:
                    totals = self.status_counts[row.current_status]
                    totals[0] += int(row.person_id not in current_players)
                    totals[1] += 1
        history.append(played)
