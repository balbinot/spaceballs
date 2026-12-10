"""Phase 1b: the signal model ``u(colour, mag | distance modulus)``.

``u`` is the density of member stars in the colour-magnitude diagram per
mag^2, for a population of one star in total (above the lowest mass in the
isochrone). It includes photometric errors, the selection limits and the
selection completeness, so its integral is the observable fraction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from .isochrone import Isochrone
from .photometry import Completeness, ErrorModel

__all__ = ["CMDGrid", "SignalModel"]


@dataclass
class CMDGrid:
    """Regular grid in (colour, magnitude). Arrays are indexed ``[icolor, imag]``."""

    color_range: tuple[float, float] = (-1.0, 2.0)
    mag_range: tuple[float, float] = (18.0, 25.5)
    dcolor: float = 0.05
    dmag: float = 0.05

    @property
    def nc(self) -> int:
        return round((self.color_range[1] - self.color_range[0]) / self.dcolor)

    @property
    def nm(self) -> int:
        return round((self.mag_range[1] - self.mag_range[0]) / self.dmag)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nc, self.nm)

    @property
    def cell_area(self) -> float:
        return self.dcolor * self.dmag

    @property
    def color_centers(self) -> np.ndarray:
        return self.color_range[0] + (np.arange(self.nc) + 0.5) * self.dcolor

    @property
    def mag_centers(self) -> np.ndarray:
        return self.mag_range[0] + (np.arange(self.nm) + 0.5) * self.dmag

    @property
    def extent(self) -> list[float]:
        return [*self.color_range, *self.mag_range]

    def index(self, color, mag):
        """Flat cell index ``icolor * nm + imag`` and an ``inside`` mask."""
        ic = np.floor((np.asarray(color, dtype=float) - self.color_range[0]) / self.dcolor)
        im = np.floor((np.asarray(mag, dtype=float) - self.mag_range[0]) / self.dmag)
        inside = (ic >= 0) & (ic < self.nc) & (im >= 0) & (im < self.nm)
        flat = np.where(inside, ic * self.nm + im, 0).astype(np.int64)
        return flat, inside


@njit
def _deposit(c, m, w, vc, vm, cov, c0, dc, nc, m0, dm, nm, nsig):  # pragma: no cover
    """Add one bivariate Gaussian per isochrone point to the grid (cell masses)."""
    out = np.zeros((nc, nm))
    for k in range(c.size):
        det = vc[k] * vm[k] - cov[k] * cov[k]
        if det <= 0.0 or w[k] <= 0.0:
            continue
        a = vm[k] / det
        b = -cov[k] / det
        d = vc[k] / det
        norm = w[k] * dc * dm / (2.0 * np.pi * np.sqrt(det))
        sc = nsig * np.sqrt(vc[k])
        sm = nsig * np.sqrt(vm[k])
        i0 = max(0, int(np.floor((c[k] - sc - c0) / dc)))
        i1 = min(nc - 1, int(np.floor((c[k] + sc - c0) / dc)))
        j0 = max(0, int(np.floor((m[k] - sm - m0) / dm)))
        j1 = min(nm - 1, int(np.floor((m[k] + sm - m0) / dm)))
        for i in range(i0, i1 + 1):
            x = c0 + (i + 0.5) * dc - c[k]
            for j in range(j0, j1 + 1):
                y = m0 + (j + 0.5) * dm - m[k]
                out[i, j] += norm * np.exp(-0.5 * (a * x * x + 2.0 * b * x * y + d * y * y))
    return out


@dataclass
class SignalModel:
    """Error-convolved isochrone density on a CMD grid.

    Parameters
    ----------
    isochrone
        The stellar population.
    grid
        Colour-magnitude grid. Its limits are the selection limits in colour
        and in the first band.
    err1, err2
        Error models of the two bands.
    completeness
        Fraction of member stars that pass the star selection, as a function
        of the first-band magnitude. Default: 1.
    mag2_max
        Faint limit in the second band (``mag - colour < mag2_max``).
    sys_err
        Error floor added in quadrature in each band (ugali uses 0.01 mag).
    correlated
        True when the catalogue colour is ``mag1 - mag2`` from the same
        ``mag1`` that is used as the magnitude axis, so their errors are
        correlated. False when the colour is measured independently.
    """

    isochrone: Isochrone
    grid: CMDGrid
    err1: ErrorModel
    err2: ErrorModel
    completeness: Completeness | None = None
    mag2_max: float | None = None
    sys_err: float = 0.01
    correlated: bool = True
    _points: tuple = field(default=None, init=False, repr=False)
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        g = self.grid
        self._points = self.isochrone.sample(0.5 * g.dcolor, 0.5 * g.dmag)
        _, m1, w, mass = self._points
        self.n_stars = float(w.sum())
        self.mean_mass = float((w * mass).sum() / w.sum())
        self._lum1 = float((w * 10 ** (-0.4 * m1)).sum() / w.sum())

    # -- selection ------------------------------------------------------------
    @property
    def selection(self) -> np.ndarray:
        """Boolean ``[icolor, imag]`` array of the cells inside the selection."""
        g = self.grid
        sel = np.ones(g.shape, dtype=bool)
        if self.mag2_max is not None:
            sel &= (g.mag_centers[None, :] - g.color_centers[:, None]) < self.mag2_max
        return sel

    def _errors(self, m1, m2):
        s1 = np.hypot(self.err1(m1), self.sys_err)
        s2 = np.hypot(self.err2(m2), self.sys_err)
        return s1, s2

    # -- the model ------------------------------------------------------------
    def pdf(self, mu: float) -> np.ndarray:
        """``u[icolor, imag]`` in mag^-2 at distance modulus ``mu``."""
        key = round(float(mu), 4)
        if key in self._cache:
            return self._cache[key]
        g = self.grid
        c, m1_abs, w, _ = self._points
        m1 = m1_abs + mu
        s1, s2 = self._errors(m1, m1 - c)
        # cell**2 / 12 stands in for integrating the Gaussian over the cell
        vc = s1**2 + s2**2 + g.dcolor**2 / 12.0
        vm = s1**2 + g.dmag**2 / 12.0
        cov = s1**2 if self.correlated else np.zeros_like(s1)
        mass = _deposit(
            c, m1, w, vc, vm, cov,
            g.color_range[0], g.dcolor, g.nc, g.mag_range[0], g.dmag, g.nm, 5.0,
        )  # fmt: skip
        u = mass / self.n_stars / g.cell_area
        if self.completeness is not None:
            u = u * self.completeness(g.mag_centers)[None, :]
        u = np.where(self.selection, u, 0.0)
        self._cache[key] = u
        return u

    def observable_fraction(self, mu: float) -> float:
        """Fraction of the stars that are in the selection at ``mu``."""
        return float(self.pdf(mu).sum() * self.grid.cell_area)

    # -- conversions ----------------------------------------------------------
    def stellar_mass(self, richness):
        """Stellar mass (Msun) in stars above the lowest isochrone mass."""
        return np.asarray(richness) * self.mean_mass

    def absolute_magnitude(self, richness):
        """Total absolute magnitude in the first band."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return -2.5 * np.log10(np.asarray(richness, dtype=float) * self._lum1)

    # -- simulation -----------------------------------------------------------
    def draw(self, richness: float, mu: float, rng=None):
        """Draw the observed stars of a population of ``richness`` stars.

        Returns ``(color, mag)`` of the stars that pass the selection.
        """
        rng = np.random.default_rng(rng)
        c, m1_abs, w, _ = self._points
        n = rng.poisson(richness)
        k = rng.choice(w.size, size=n, p=w / w.sum())
        m1, m2 = m1_abs[k] + mu, m1_abs[k] - c[k] + mu
        s1, s2 = self._errors(m1, m2)
        o1 = m1 + s1 * rng.standard_normal(n)
        if self.correlated:
            color = o1 - (m2 + s2 * rng.standard_normal(n))
        else:
            color = c[k] + np.hypot(s1, s2) * rng.standard_normal(n)
        _, keep = self.grid.index(color, o1)
        if self.mag2_max is not None:
            keep &= (o1 - color) < self.mag2_max
        if self.completeness is not None:
            keep &= rng.random(n) < self.completeness(o1)
        return color[keep], o1[keep]
