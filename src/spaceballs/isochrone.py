"""Phase 1a: isochrones as IMF-weighted points in two bands.

``Isochrone`` is deliberately a thin container (absolute magnitudes in two
bands, initial mass, current mass, cumulative IMF, evolutionary label), so
any isochrone library can feed it through ``Isochrone.from_arrays``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Isochrone", "kroupa_cumulative", "read_parsec"]


def kroupa_cumulative(mass) -> np.ndarray:
    """Cumulative number of stars below ``mass`` for a Kroupa (2001) IMF.

    Slopes 1.3 below 0.5 Msun and 2.3 above; lower limit 0.08 Msun. Only
    differences of this function are used, so the normalisation is arbitrary.
    """
    m = np.maximum(np.asarray(mass, dtype=float), 0.08)

    def seg(a, b, alpha):  # integral of m**-alpha from a to b
        return (b ** (1 - alpha) - a ** (1 - alpha)) / (1 - alpha)

    low = seg(0.08, np.minimum(m, 0.5), 1.3)
    high = 0.5 * seg(0.5, np.maximum(m, 0.5), 2.3)  # 0.5 = continuity at 0.5 Msun
    return low + high


@dataclass
class Isochrone:
    """A single stellar population in two bands.

    Parameters
    ----------
    mag1, mag2
        Absolute magnitudes; the colour is ``mag1 - mag2``.
    mini
        Initial mass (Msun), increasing along the isochrone.
    mass
        Current mass (Msun). Defaults to ``mini``.
    int_imf
        Cumulative IMF (number of stars with initial mass below ``mini``).
        Defaults to a Kroupa IMF.
    label
        Evolutionary stage per point (PARSEC convention: 1 MS, 2 SGB, 3 RGB,
        4-6 core He burning, 7 EAGB, 8 TP-AGB, 9 post-AGB). Optional; used to
        avoid joining the RGB tip to the horizontal branch.
    """

    mag1: np.ndarray
    mag2: np.ndarray
    mini: np.ndarray
    mass: np.ndarray | None = None
    int_imf: np.ndarray | None = None
    label: np.ndarray | None = None
    name: str = ""

    def __post_init__(self):
        self.mag1 = np.asarray(self.mag1, dtype=float)
        self.mag2 = np.asarray(self.mag2, dtype=float)
        self.mini = np.asarray(self.mini, dtype=float)
        self.mass = self.mini.copy() if self.mass is None else np.asarray(self.mass, dtype=float)
        if self.int_imf is None:
            self.int_imf = kroupa_cumulative(self.mini)
        self.int_imf = np.asarray(self.int_imf, dtype=float)
        if self.label is None:
            self.label = np.ones(self.mini.size, dtype=int)
        self.label = np.asarray(self.label, dtype=int)
        n = self.mini.size
        for a in (self.mag1, self.mag2, self.mass, self.int_imf, self.label):
            if a.size != n:
                raise ValueError("isochrone arrays must have the same length")

    @classmethod
    def from_arrays(cls, mag1, mag2, mini, **kw) -> Isochrone:
        """Build from plain arrays (hook for other isochrone libraries)."""
        return cls(mag1, mag2, mini, **kw)

    @property
    def color(self) -> np.ndarray:
        return self.mag1 - self.mag2

    def sample(self, dcolor: float = 0.02, dmag: float = 0.02, max_jump: float = 1.0):
        """Break the isochrone into points no further apart than the given steps.

        Each tabulated segment carries the number of stars between its ends
        (difference of the cumulative IMF), shared equally between its
        sub-points. Segments that jump between evolutionary branches (RGB tip
        to horizontal branch) or by more than ``max_jump`` mag are skipped.

        Returns
        -------
        (color, mag1, weight, mass)
            Arrays of sub-points. ``weight`` sums to the number of stars kept.
        """
        c, m = self.color, self.mag1
        dn = np.diff(self.int_imf)
        dcol, dm = np.diff(c), np.diff(m)
        ok = (dn > 0) & np.isfinite(dcol) & np.isfinite(dm)
        ok &= (np.abs(dcol) < max_jump) & (np.abs(dm) < max_jump)
        ok &= ~((self.label[:-1] <= 3) & (self.label[1:] >= 4))
        nsub = np.ceil(np.maximum(np.abs(dcol) / dcolor, np.abs(dm) / dmag)).astype(int)
        nsub = np.clip(nsub, 1, 10000)
        out_c, out_m, out_w, out_mass = [], [], [], []
        for k in np.flatnonzero(ok):
            t = (np.arange(nsub[k]) + 0.5) / nsub[k]
            out_c.append(c[k] + t * dcol[k])
            out_m.append(m[k] + t * dm[k])
            out_w.append(np.full(nsub[k], dn[k] / nsub[k]))
            out_mass.append(self.mass[k] + t * (self.mass[k + 1] - self.mass[k]))
        if not out_c:
            raise ValueError("the isochrone has no usable segments")
        return tuple(np.concatenate(a) for a in (out_c, out_m, out_w, out_mass))


def read_parsec(
    path,
    band1: str = "VISmag",
    band2: str = "Hmag",
    log_age: float | None = None,
    mh: float | None = None,
    max_label: int = 7,
) -> Isochrone:
    """Read one isochrone from a PARSEC/CMD output table.

    Parameters
    ----------
    path
        Text file as written by the CMD web interface.
    band1, band2
        Column names of the two bands (the colour is ``band1 - band2``).
    log_age, mh
        Pick the isochrone closest to these values when the file holds
        several. The first one is used by default.
    max_label
        Drop later evolutionary stages (default: drop TP-AGB and post-AGB).
    """
    names = None
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            if "Mini" in line and "logAge" in line:
                names = line.lstrip("#").split()
    if names is None:
        raise ValueError(f"no PARSEC column header found in {path}")
    for need in ("Mini", "int_IMF", "Mass", "label", "logAge", "MH", band1, band2):
        if need not in names:
            raise ValueError(f"column {need!r} not in {path}; available: {names}")
    data = np.atleast_2d(np.loadtxt(path, comments="#"))
    col = {n: data[:, i] for i, n in enumerate(names)}

    ages, mhs = col["logAge"], col["MH"]
    age0 = ages[0] if log_age is None else ages[np.argmin(np.abs(ages - log_age))]
    sel = np.isclose(ages, age0)
    mh0 = mhs[sel][0] if mh is None else mhs[sel][np.argmin(np.abs(mhs[sel] - mh))]
    sel &= np.isclose(mhs, mh0)
    sel &= col["label"] <= max_label

    return Isochrone(
        col[band1][sel],
        col[band2][sel],
        col["Mini"][sel],
        mass=col["Mass"][sel],
        int_imf=col["int_IMF"][sel],
        label=col["label"][sel].astype(int),
        name=f"logAge={age0:.2f} [M/H]={mh0:.2f}",
    )
