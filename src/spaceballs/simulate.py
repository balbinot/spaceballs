"""Simulated stellar systems, for tests and injection-recovery runs."""

from __future__ import annotations

import numpy as np
import polars as pl

from .projection import tangent_inverse
from .signal import SignalModel

__all__ = ["plummer_offsets", "simulate_object"]


def plummer_offsets(n: int, rh: float, rng=None, truncate: float = 6.0):
    """Offsets ``(dx, dy)`` drawn from a Plummer profile cut at ``truncate * rh``."""
    rng = np.random.default_rng(rng)
    fmax = truncate**2 / (1.0 + truncate**2)
    f = rng.random(n) * fmax
    r = rh * np.sqrt(f / (1.0 - f))
    phi = rng.random(n) * 2.0 * np.pi
    return r * np.cos(phi), r * np.sin(phi)


def simulate_object(
    model: SignalModel,
    lon0: float,
    lat0: float,
    mu: float,
    richness: float,
    rh: float,
    rng=None,
) -> pl.DataFrame:
    """Observed stars of a Plummer-shaped population.

    Parameters
    ----------
    mu
        Distance modulus.
    richness
        Total number of stars above the lowest isochrone mass.
    rh
        Half-light radius in degrees.

    Returns
    -------
    polars.DataFrame
        Columns ``ra``, ``dec``, ``color``, ``mag`` of the stars that pass the
        selection of ``model``.
    """
    rng = np.random.default_rng(rng)
    color, mag = model.draw(richness, mu, rng)
    dx, dy = plummer_offsets(color.size, rh, rng)
    ra, dec = tangent_inverse(dx, dy, lon0, lat0)
    return pl.DataFrame({"ra": ra, "dec": dec, "color": color, "mag": mag})
