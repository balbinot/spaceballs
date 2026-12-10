"""Phase 4: candidates from the significance cube, and checks against false positives."""

from __future__ import annotations

import numpy as np
import polars as pl
from astro_polars.sphere import angular_separation
from scipy import ndimage
from scipy.optimize import brentq
from scipy.signal import fftconvolve

from .scan import (
    PatchData,
    ScanResult,
    background_scale,
    cell_weights,
    plummer_kernel,
    significance,
)
from .signal import SignalModel

__all__ = [
    "add_map_value",
    "find_candidates",
    "galaxy_significance",
    "match_known",
    "refine_candidates",
]

# fmt: off
SCHEMA = {
    "ra": pl.Float64, "dec": pl.Float64, "z": pl.Float64, "mu": pl.Float64,
    "distance_kpc": pl.Float64, "rh_arcmin": pl.Float64, "richness": pl.Float64,
    "n_pix": pl.Int64, "mu_min": pl.Float64, "mu_max": pl.Float64,
    "coverage": pl.Float64, "ix": pl.Int64, "iy": pl.Int64, "imu": pl.Int64, "iscale": pl.Int64,
}
# fmt: on


def find_candidates(
    result: ScanResult,
    threshold: float = 4.5,
    model: SignalModel | None = None,
    min_pixels: int = 1,
) -> pl.DataFrame:
    """Connected regions of the cube above ``threshold``, one row per region.

    Regions are connected in position and in distance modulus (as in ugali's
    candidate search). Each row describes the peak of its region.

    Columns: ``ra``, ``dec``, ``z``, ``mu``, ``distance_kpc``, ``rh_arcmin``
    (best kernel), ``richness`` (first estimate, total number of stars),
    ``n_pix`` (voxels above threshold), ``mu_min``/``mu_max`` (extent in
    distance modulus), ``coverage`` (covered fraction at the peak) and the
    map pixel ``ix``, ``iy``. With ``model``: ``n_obs`` (observed member
    stars), ``stellar_mass`` and ``abs_mag`` (first band).
    """
    z = result.z
    with np.errstate(invalid="ignore"):
        mask = np.isfinite(z) & (z > threshold)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    rows = []
    if n:
        idx = np.arange(1, n + 1)
        sizes = ndimage.sum(mask, labels, idx)
        peaks = ndimage.maximum_position(np.where(mask, z, -np.inf), labels, idx)
        slices = ndimage.find_objects(labels)
        for k, (jm, iy, ix) in enumerate(peaks):
            if sizes[k] < min_pixels:
                continue
            ra, dec = result.patch.pixel_lonlat(ix, iy)
            mu = float(result.mus[jm])
            sl = slices[k][0]
            rows.append(
                {
                    "ra": float(ra),
                    "dec": float(dec),
                    "z": float(z[jm, iy, ix]),
                    "mu": mu,
                    "distance_kpc": 10 ** (mu / 5.0 + 1.0) / 1e3,
                    "rh_arcmin": float(result.scales[result.iscale[jm, iy, ix]] * 60.0),
                    "richness": float(result.richness[jm, iy, ix]),
                    "n_pix": int(sizes[k]),
                    "mu_min": float(result.mus[sl.start]),
                    "mu_max": float(result.mus[sl.stop - 1]),
                    "coverage": float(result.coverage[iy, ix]),
                    "ix": int(ix),
                    "iy": int(iy),
                    "imu": int(jm),
                    "iscale": int(result.iscale[jm, iy, ix]),
                }
            )
    out = pl.DataFrame(rows, schema=SCHEMA).sort("z", descending=True)
    return _add_physical(out, model) if model is not None else out


def _add_physical(cands: pl.DataFrame, model: SignalModel) -> pl.DataFrame:
    r = cands["richness"].to_numpy()
    f = np.array([model.observable_fraction(m) for m in cands["mu"].to_numpy()])
    return cands.with_columns(
        n_obs=pl.Series(r * f, dtype=pl.Float64),
        stellar_mass=pl.Series(np.asarray(model.stellar_mass(r), float), dtype=pl.Float64),
        abs_mag=pl.Series(np.asarray(model.absolute_magnitude(r), float), dtype=pl.Float64),
    )


def refine_candidates(candidates: pl.DataFrame, result: ScanResult) -> pl.DataFrame:
    """Exact likelihood ratio at each candidate (ugali's test statistic).

    At the position, distance modulus and size of each candidate the
    likelihood::

        log L = -richness * f + sum_i log(1 + richness * w_i K_i)

    is maximised over the richness, star by star. Unlike the map value ``z``
    this stays valid when only a few stars contribute.

    Adds ``ts`` (``2 log L`` at the maximum), ``sig`` (``sqrt(ts)``) and
    replaces ``richness`` (and the columns derived from it) by the maximum
    likelihood value.
    """
    data, model, bg = result.data, result.model, result.background
    if data is None or model is None or bg is None:
        raise ValueError("the scan result does not carry its data and models")
    if candidates.height == 0:
        return candidates.with_columns(
            ts=pl.lit(None, dtype=pl.Float64), sig=pl.lit(None, dtype=pl.Float64)
        )
    patch = data.patch
    n = patch.n
    sy, sx = data.ipix // n, data.ipix % n
    sigma_pix = result.bg_sigma / patch.pixscale if result.bg_sigma else None
    kernels = {}
    ts = np.zeros(candidates.height)
    rich = np.zeros(candidates.height)
    imu = candidates["imu"].to_numpy()
    for jm in np.unique(imu):
        w, e0, _ = cell_weights(model, bg, result.mus[jm])
        wstar = w.ravel()[data.icell]
        scale = background_scale(data.star_map(w), data.coverage, e0, patch.pixel_area, sigma_pix)
        for row in np.flatnonzero(imu == jm):
            c = candidates.row(int(row), named=True)
            i = c["iscale"]
            if i not in kernels:
                k = plummer_kernel(result.scales[i], patch.pixscale)
                kernels[i] = (k, fftconvolve(data.coverage, k, mode="same"))
            k, kcov = kernels[i]
            half = k.shape[0] // 2
            dy, dx = sy - c["iy"], sx - c["ix"]
            near = (np.abs(dy) <= half) & (np.abs(dx) <= half) & (wstar > 0)
            s = scale[c["iy"], c["ix"]]
            f = e0 * kcov[c["iy"], c["ix"]]
            if not near.any() or not (s > 0) or not (f > 0):
                continue
            t = wstar[near] * k[dy[near] + half, dx[near] + half] / (patch.pixel_area * s)
            t = t[t > 0]
            if t.size == 0 or t.sum() <= f:
                continue  # the likelihood peaks at zero richness

            def slope(lam, t=t, f=f):
                return (t / (1.0 + lam * t)).sum() - f

            lam = brentq(slope, 0.0, t.size / f)
            rich[row] = lam
            ts[row] = 2.0 * (np.log1p(lam * t).sum() - lam * f)
    out = candidates.with_columns(
        richness=pl.Series(rich), ts=pl.Series(ts), sig=pl.Series(np.sqrt(np.maximum(ts, 0.0)))
    )
    if "n_obs" in out.columns:
        out = _add_physical(out, model)
    return out.sort("ts", descending=True)


def galaxy_significance(
    galaxies: PatchData, scales, bg_sigma: float | None = 0.5, min_coverage: float = 0.5
) -> np.ndarray:
    """Significance map ``[iy, ix]`` of overdensities of galaxies (unit weights).

    A stellar candidate that sits on a galaxy overdensity is likely a galaxy
    cluster whose faint members leak into the star sample. Use
    ``add_map_value`` to read this map at the candidates.
    """
    patch = galaxies.patch
    counts = galaxies.star_map()
    density = galaxies.n_stars / galaxies.area
    kernels = [plummer_kernel(s, patch.pixscale) for s in np.atleast_1d(scales)]
    z, _, _ = significance(
        counts, counts, galaxies.coverage, density, density, kernels, patch.pixel_area,
        bg_sigma_pix=bg_sigma / patch.pixscale if bg_sigma else None,
        min_coverage=min_coverage,
    )  # fmt: skip
    return z


def add_map_value(candidates: pl.DataFrame, values: np.ndarray, name: str) -> pl.DataFrame:
    """Add column ``name`` with ``values[iy, ix]`` at each candidate."""
    v = values[candidates["iy"].to_numpy(), candidates["ix"].to_numpy()]
    return candidates.with_columns(pl.Series(name, np.asarray(v, dtype=float)))


def match_known(
    candidates: pl.DataFrame,
    known: pl.DataFrame,
    radius: float = 0.2,
    lon: str = "ra",
    lat: str = "dec",
    name: str = "name",
) -> pl.DataFrame:
    """Flag candidates near known objects.

    Adds ``known`` (name of the nearest known object within ``radius``
    degrees, or null) and ``known_sep`` (its separation in degrees).
    """
    if candidates.height == 0 or known.height == 0:
        return candidates.with_columns(
            known=pl.lit(None, dtype=pl.String), known_sep=pl.lit(None, dtype=pl.Float64)
        )
    sep = angular_separation(
        candidates["ra"].to_numpy()[:, None],
        candidates["dec"].to_numpy()[:, None],
        known[lon].cast(pl.Float64).to_numpy()[None, :],
        known[lat].cast(pl.Float64).to_numpy()[None, :],
    )
    j = np.nanargmin(np.where(np.isfinite(sep), sep, np.inf), axis=1)
    best = sep[np.arange(sep.shape[0]), j]
    names = known[name].cast(pl.String).to_numpy()[j]
    ok = best <= radius
    return candidates.with_columns(
        known=pl.Series([n if o else None for n, o in zip(names, ok)], dtype=pl.String),
        known_sep=pl.Series(np.where(ok, best, np.nan), dtype=pl.Float64).fill_nan(None),
    )
