"""Composite count model for lineup-adjusted, time-safe K/D estimates."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, logit

REFERENCE_MAPS = ("Ancient", "Inferno", "Mirage", "Nuke")


def _valid_rows(history):
    counts = history[["rounds", "kills", "deaths"]].apply(pd.to_numeric, errors="coerce")
    rounds, kills, deaths = (counts[column].to_numpy(dtype=float, na_value=np.nan) for column in counts)
    keep = np.isfinite(counts).all(axis=1) & (counts.mod(1) == 0).all(axis=1)
    keep &= (rounds > 0) & (kills >= 0) & (kills <= 5 * rounds) & (deaths >= 0) & (deaths <= rounds)
    if "valid_kd" in history:
        keep &= history["valid_kd"].eq(True).fillna(False)
    ids = history["player_id"].astype("string").str.strip()
    maps = history["map_name_clean"].astype("string").str.strip()
    opponent_lists = history["opponent_roster_key"].astype("string").fillna("").str.split("|")
    keep &= ids.notna() & ids.ne("") & maps.notna() & maps.ne("")
    keep &= opponent_lists.str.len().eq(5)
    positions = np.flatnonzero(keep.fillna(False))
    ids = ids.iloc[positions].to_numpy(dtype=str)
    opponents = np.asarray(opponent_lists.iloc[positions].tolist(), dtype=str).reshape(-1, 5)
    opponents = np.char.strip(opponents)
    ordered_opponents = np.sort(opponents, axis=1)
    valid_rosters = (
        (opponents != "").all(axis=1)
        & (opponents != ids[:, None]).all(axis=1)
        & (ordered_opponents[:, :-1] != ordered_opponents[:, 1:]).all(axis=1)
    )
    positions = positions[valid_rosters]
    return history.iloc[positions], counts.iloc[positions], ids[valid_rosters], opponents[valid_rosters]


class JointKDModel:
    """Fit centered player effects with a sparse own/opponent representation."""

    def __init__(self, penalty=0.01, max_iter=300):
        if not np.isfinite(penalty) or penalty < 0 or max_iter < 1:
            raise ValueError("Expected a finite nonnegative penalty and positive max_iter.")
        self.penalty = float(penalty)
        self.max_iter = int(max_iter)
        self.known_player_ids = frozenset()
        self._result = None
        self._asof = None

    def _prepare(self, history):
        rows, counts, ids, opponents = _valid_rows(history)
        if not len(rows):
            raise RuntimeError("No valid player-map rows with complete opponent rosters.")
        players, codes = np.unique(np.r_[ids, opponents.ravel()], return_inverse=True)
        self._players = pd.Index(players)
        n = len(rows)
        self._own = csr_matrix((np.ones(n), (np.arange(n), codes[:n])), shape=(n, len(players)))
        self._opponents = csr_matrix(
            (np.full(5 * n, 0.2), (np.repeat(np.arange(n), 5), codes[n:])),
            shape=self._own.shape,
        )
        maps, self._map_codes = np.unique(
            rows["map_name_clean"].astype("string").str.strip().to_numpy(dtype=str), return_inverse=True
        )
        self._maps = pd.Index(maps)
        self._rounds, self._kills, self._deaths = counts.to_numpy(dtype=float).T
        self._log_rounds = np.log(self._rounds)
        self._form = np.zeros(n)
        if "own_form_180_before_map" in rows:
            form = pd.to_numeric(rows["own_form_180_before_map"], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            self._form = np.where((form >= 0) & (form <= 1), form - 0.5, 0)

    def _unpack(self, theta):
        players, maps = len(self._players), len(self._maps)
        return np.split(theta, [players, 2 * players, 2 * players + maps, 2 * players + 2 * maps])

    def objective_and_gradient(self, theta):
        """Evaluate the mean composite negative log likelihood and its derivative."""
        raw_a, raw_b, alpha_k, alpha_d, gammas = self._unpack(theta)
        a, b = raw_a - raw_a.mean(), raw_b - raw_b.mean()
        eta_k = self._log_rounds + alpha_k[self._map_codes] + self._own @ a - self._opponents @ b
        eta_k += gammas[0] * self._form
        eta_d = alpha_d[self._map_codes] + self._opponents @ a - self._own @ b
        eta_d += gammas[1] * self._form
        expected_kills = np.exp(eta_k)
        loss = np.mean(
            expected_kills
            - self._kills * eta_k
            + self._rounds * np.logaddexp(0, eta_d)
            - self._deaths * eta_d
        )
        loss += self.penalty * (raw_a @ raw_a + raw_b @ raw_b) / 2
        n = len(eta_k)
        kill_error = (expected_kills - self._kills) / n
        death_error = (self._rounds * expit(eta_d) - self._deaths) / n
        ga = self._own.T @ kill_error + self._opponents.T @ death_error
        gb = -self._opponents.T @ kill_error - self._own.T @ death_error
        gradient = np.r_[
            ga - ga.mean() + self.penalty * raw_a,
            gb - gb.mean() + self.penalty * raw_b,
            np.bincount(self._map_codes, weights=kill_error, minlength=len(alpha_k)),
            np.bincount(self._map_codes, weights=death_error, minlength=len(alpha_d)),
            self._form @ kill_error,
            self._form @ death_error,
        ]
        return float(loss), gradient

    def _fit_global_intercepts(self, a, b, gammas):
        """Refit pooled intercepts with the estimated player and form effects fixed."""
        kill_offset = self._log_rounds + self._own @ a - self._opponents @ b + gammas[0] * self._form
        ratio = self._kills.sum() / np.exp(kill_offset).sum()
        self._global_alpha_k = float(np.log(np.clip(ratio, np.exp(-6), np.exp(1))))
        death_offset = self._opponents @ a - self._own @ b + gammas[1] * self._form

        def score(alpha):
            return float(self._rounds @ expit(alpha + death_offset) - self._deaths.sum())

        if score(-6) >= 0:
            self._global_alpha_d = -6.0
        elif score(6) <= 0:
            self._global_alpha_d = 6.0
        else:
            self._global_alpha_d = float(brentq(score, -6, 6))

    def fit(self, history):
        """Use only valid player-map counts and five distinct opposing IDs per row."""
        self._result = None
        self._asof = None
        self.known_player_ids = frozenset()
        self._prepare(history)
        players, maps = len(self._players), len(self._maps)
        init_k = np.log(np.clip(self._kills.sum() / self._rounds.sum(), np.exp(-6), np.exp(1)))
        init_d = logit(np.clip(self._deaths.sum() / self._rounds.sum(), expit(-6), expit(6)))
        initial = np.r_[np.zeros(2 * players), np.full(maps, init_k), np.full(maps, init_d), 0, 0]
        self._bounds = np.array(
            [(-4, 4)] * (2 * players) + [(-6, 1)] * maps + [(-6, 6)] * maps + [(-4, 4)] * 2
        )
        result = minimize(
            self.objective_and_gradient,
            initial,
            method="L-BFGS-B",
            jac=True,
            bounds=self._bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-11, "gtol": 1e-7},
        )
        if (
            not result.success
            or not np.isfinite(result.fun)
            or not np.isfinite(result.x).all()
            or not np.isfinite(result.jac).all()
        ):
            raise RuntimeError(
                f"Joint K/D optimization failed (status {result.status}): {result.message}"
            )
        raw_a, raw_b, _, _, gammas = self._unpack(result.x)
        self._fit_global_intercepts(raw_a - raw_a.mean(), raw_b - raw_b.mean(), gammas)
        self.known_player_ids = frozenset(self._players)
        self._result = result
        return self

    def _check_fitted(self):
        if self._result is None:
            raise RuntimeError("Joint K/D model must be fitted before use.")

    def standardized_kd(self, player_ids, reference_maps=REFERENCE_MAPS):
        """Average expected K / expected D across neutral reference map settings."""
        self._check_fitted()
        reference_maps = list(reference_maps)
        if not reference_maps:
            raise ValueError("At least one reference map is required.")
        raw_a, raw_b, alpha_k, alpha_d, _ = self._unpack(self._result.x)
        players = self._players.get_indexer(list(player_ids))
        maps = self._maps.get_indexer(reference_maps)
        attack = np.r_[raw_a - raw_a.mean(), 0.0][players, None]
        survival = np.r_[raw_b - raw_b.mean(), 0.0][players, None]
        kill_intercept = np.r_[alpha_k, self._global_alpha_k][maps]
        death_intercept = np.r_[alpha_d, self._global_alpha_d][maps]
        return (np.exp(kill_intercept + attack) / expit(death_intercept - survival)).mean(axis=1)

    def state(self):
        """Return optimizer and player graph diagnostics for the fitted window."""
        self._check_fitted()
        result = self._result
        raw_a, raw_b, alpha_k, alpha_d, gamma = self._unpack(result.x)
        lower = np.isclose(result.x, self._bounds[:, 0], rtol=0, atol=1e-8)
        upper = np.isclose(result.x, self._bounds[:, 1], rtol=0, atol=1e-8)
        projected = np.where((lower & (result.jac > 0)) | (upper & (result.jac < 0)), 0, result.jac)
        components, graph_labels = connected_components(self._own.T @ self._opponents, directed=False)
        fallback = [name for name in REFERENCE_MAPS if name not in self._maps]
        return {
            "penalty": self.penalty,
            "max_iter": self.max_iter,
            "observations": len(self._rounds),
            "players": len(self._players),
            "maps": self._maps.tolist(),
            "optimizer_success": bool(result.success),
            "optimizer_status": int(result.status),
            "optimizer_message": str(result.message),
            "optimizer_iterations": int(result.nit),
            "objective": float(result.fun),
            "gradient_norm": float(np.linalg.norm(result.jac)),
            "projected_gradient_norm": float(np.linalg.norm(projected)),
            "sum_attack": float((raw_a - raw_a.mean()).sum()),
            "sum_survival": float((raw_b - raw_b.mean()).sum()),
            "active_bounds": {"lower": int(lower.sum()), "upper": int(upper.sum())},
            "connected_components": int(components),
            "largest_component_fraction": float(np.bincount(graph_labels).max() / len(self._players)),
            "map_intercepts_kill": dict(zip(self._maps.tolist(), alpha_k.tolist())),
            "map_intercepts_death": dict(zip(self._maps.tolist(), alpha_d.tolist())),
            "global_intercepts": {"kill": self._global_alpha_k, "death": self._global_alpha_d},
            "own_form_coefficients": {"kill": float(gamma[0]), "death": float(gamma[1])},
            "reference_maps": list(REFERENCE_MAPS),
            "reference_map_fallbacks": fallback,
            "reference_map_fallback_count": len(fallback),
            "estimand": "Mean of expected kills / expected deaths in neutral reference map settings.",
            "asof": self._asof,
        }


def fit_asof(history, cutoff, window_days=90, delay_hours=24, penalty=0.01, max_iter=300):
    """Fit on rows inside the rolling window and available strictly before cutoff."""
    if window_days <= 0 or delay_hours < 0:
        raise ValueError("Expected a positive lookback window and nonnegative availability delay.")
    cutoff = pd.to_datetime(cutoff, utc=True, errors="raise")
    if pd.isna(cutoff):
        raise ValueError("A valid cutoff time is required.")
    earliest = cutoff - pd.Timedelta(days=window_days)
    starts = pd.to_datetime(history["series_start"], utc=True, errors="coerce")
    ready = starts + pd.Timedelta(hours=delay_hours)
    selected = history.loc[starts.ge(earliest) & ready.lt(cutoff)]
    model = JointKDModel(penalty=penalty, max_iter=max_iter).fit(selected)
    model._asof = {
        "cutoff": cutoff.isoformat(),
        "window_start": earliest.isoformat(),
        "window_days": window_days,
        "delay_hours": delay_hours,
    }
    return model
