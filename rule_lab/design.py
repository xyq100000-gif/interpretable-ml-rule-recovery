"""Independent simulations with known rules. Models receive no truth metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASE_SEED = 71173
REPLICATES = 100
N = 256
WIDE = 512
CUTS = ((-0.6, 0.3), (-0.3, 0.55), (-0.45, 0.45), (-0.25, 0.65))
DIRECTIONS = (1, -1, -1, 1)
INTERCEPT = 4
SLOPES = (7, -3)
CUT_TOLERANCE = 0.15


@dataclass(frozen=True)
class Scenario:
    name: str
    p: int = 16
    clan_sd: float = 0.10
    rank_sd: float = 0.0
    score_sd: float = 1.0
    proxy_rho: float = 0.0
    null: bool = False


SCENARIOS = (
    Scenario("reference"),
    Scenario("wide", p=WIDE),
    Scenario("noise", 16, 0.65, 0.40, 6.0),
    Scenario("wide_noise", WIDE, 0.65, 0.40, 6.0),
    Scenario("proxy", proxy_rho=0.999),
    Scenario("copies", proxy_rho=1.0),
    Scenario("null", null=True),
    Scenario("null_wide", p=WIDE, null=True),
)


@dataclass(frozen=True)
class Sample:
    x: np.ndarray
    clan: np.ndarray
    rank: np.ndarray | None = None
    score: np.ndarray | None = None

    def take(self, rows: np.ndarray) -> Sample:
        return Sample(
            self.x[rows],
            self.clan[rows],
            None if self.rank is None else self.rank[rows],
            None if self.score is None else self.score[rows],
        )


@dataclass(frozen=True)
class Truth:
    # Entries give the observed column indices of the eight generating variables.
    signals: tuple[int, ...]
    proxies: tuple[int, ...] = ()

    def original(self, column: int) -> int:
        if column in self.proxies:
            return self.signals[self.proxies.index(column)]
        return column


@dataclass(frozen=True)
class Draw:
    sample: Sample
    truth: Truth | None
    shifted_x: np.ndarray | None


def draw(scenario: Scenario, replicate: int) -> Draw:
    """Share latent values across settings within a replicate, then hide column order."""
    if not 16 <= scenario.p <= WIDE or not 0 <= scenario.proxy_rho <= 1:
        raise ValueError("The design needs 16–512 columns and a valid proxy correlation")
    if min(scenario.clan_sd, scenario.rank_sd, scenario.score_sd) < 0:
        raise ValueError("Noise scales must be nonnegative")
    rng = np.random.default_rng([BASE_SEED, replicate])
    z = rng.standard_normal((N, WIDE))
    errors = rng.standard_normal((N, 4))
    null_clan = rng.integers(0, 4, N)
    order = rng.permutation(scenario.p)
    x = z[:, order]
    if scenario.null:
        return Draw(Sample(x, null_clan), None, None)

    bits = (z[:, :2] + scenario.clan_sd * errors[:, :2] >= 0).astype(int)
    clan = 2 * bits[:, 0] + bits[:, 1]
    driver = z[np.arange(N), 2 + clan] + scenario.rank_sd * errors[:, 2]
    ascending = (driver[:, None] >= np.asarray(CUTS)[clan]).sum(axis=1)
    rank = np.where(np.asarray(DIRECTIONS)[clan] > 0, ascending, 2 - ascending)
    score = INTERCEPT + z[:, 6:8] @ SLOPES + scenario.score_sd * errors[:, 3]

    inverse = np.argsort(order)
    signals = tuple(map(int, inverse[:8]))
    proxies = ()
    shifted_x = None
    if scenario.proxy_rho:
        # Keep the original independent draws for a paired test-only perturbation.
        shifted_x = x.copy()
        proxies = tuple(map(int, inverse[8:16]))
        rho = scenario.proxy_rho
        x[:, proxies] = rho * z[:, :8] + np.sqrt(1 - rho**2) * z[:, 8:16]

    return Draw(Sample(x, clan, rank, score), Truth(signals, proxies), shifted_x)
