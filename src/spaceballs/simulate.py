"""Simulated stellar systems, for tests and injection-recovery runs."""

from __future__ import annotations

import numpy as np
import polars as pl

from .isochrone import Isochrone
from .projection import tangent_inverse
from .signal import CMDGrid, SignalModel

__all__ = ["plummer_offsets", "simulate_field", "simulate_object", "toy_isochrone"]


def toy_isochrone(feh: float = -2.0) -> Isochrone:
    """A schematic old population: main sequence, turn-off and giant branch.

    Made of analytic curves so that examples and tests need no stellar-model
    files. It is not a physical model. ``feh`` moves the curves the way
    metallicity does at a fixed age (a redder and fainter turn-off, a redder
    and more curved giant branch for higher ``feh``), by amounts that are of
    the right order for an optical minus near-infrared colour. For real work
    use ``read_parsec`` or ``Isochrone.from_arrays``.
    """
    x = feh + 2.0
    m_to = 0.78 + 0.03 * x  # turn-off mass
    mag_to = 4.0 + 0.15 * x
    col_to = 0.45 + 0.12 * x
    mini = np.concatenate([np.linspace(0.1, m_to, 60), np.linspace(m_to + 0.001, m_to + 0.02, 40)])
    ms = mini <= m_to
    up = np.clip(mini - m_to, 0.0, None) / 0.02  # 0 at the turn-off, 1 at the tip
    mag1 = np.where(ms, mag_to - 9.0 * np.log10(mini / m_to), mag_to - up * 6.5)
    color = np.where(ms, col_to + 1.2 * (m_to - mini), col_to + (0.6 + 0.25 * x) * up**1.5)
    label = np.where(ms, 1, 3)
    return Isochrone(mag1, mag1 - color, mini, label=label, name=f"toy [Fe/H]={feh:+.2f}")


def simulate_field(
    n: int,
    half_size: float,
    grid: CMDGrid,
    lon0: float = 50.0,
    lat0: float = -40.0,
    rng=None,
) -> pl.DataFrame:
    """Field stars spread evenly over a square, with a smooth CMD.

    The square has sides of ``2 * half_size`` degrees in the tangent plane at
    ``(lon0, lat0)``. Magnitudes rise towards the faint limit of ``grid`` and
    colours follow a broad Gaussian, which is enough to exercise the search.

    Returns
    -------
    polars.DataFrame
        Columns ``ra``, ``dec``, ``color``, ``mag``.
    """
    rng = np.random.default_rng(rng)
    xi = rng.uniform(-half_size, half_size, n)
    eta = rng.uniform(-half_size, half_size, n)
    ra, dec = tangent_inverse(xi, eta, lon0, lat0)
    mag = grid.mag_range[0] + (grid.mag_range[1] - grid.mag_range[0]) * rng.random(n) ** 0.5
    color = rng.normal(0.8, 0.5, n)
    return pl.DataFrame({"ra": ra, "dec": dec, "color": color, "mag": mag})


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
