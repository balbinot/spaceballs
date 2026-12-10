"""Phase 3: matched-filter significance maps.

For a population of ``richness`` stars at position ``x`` the likelihood used
by ugali is::

    log L = -richness * f + sum_i log(1 + richness * u_i K_i / b_i)

with ``u`` the CMD signal density, ``b`` the background density, ``K`` the
spatial profile and ``f`` the expected fraction of observed stars. Its score
(derivative at ``richness = 0``) is::

    U(x) = sum_i w_i K(x - x_i) - f(x),      w_i = u_i / b_i

which has zero mean and variance ``sum_i w_i^2 K_i^2`` when there is no
object. ``z = U / sqrt(var)`` is the detection significance and ``U / var``
the first estimate of the richness. Both sums are convolutions of weighted
star maps with ``K`` and ``K^2``, so a whole patch costs a few FFTs per
distance modulus and kernel size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from .background import BackgroundModel
from .footprint import Footprint
from .projection import Patch, tangent_expr
from .signal import CMDGrid, SignalModel

__all__ = [
    "PatchData",
    "ScanResult",
    "background_scale",
    "cell_weights",
    "load_patch",
    "plummer_kernel",
    "scan_patch",
    "significance",
]


def plummer_kernel(
    rh: float, pixscale: float, truncate: float = 6.0, oversample: int = 5
) -> np.ndarray:
    """Pixel-integrated Plummer profile with half-light radius ``rh`` (unit sum).

    ``rh`` and ``pixscale`` are in the same units. The profile is cut at
    ``truncate * rh`` and renormalised.
    """
    half = max(1, int(np.ceil(truncate * rh / pixscale)))
    n = (2 * half + 1) * oversample
    v = (np.arange(n) + 0.5) / oversample - (half + 0.5)
    xx, yy = np.meshgrid(v * pixscale, v * pixscale)
    r2 = xx**2 + yy**2
    k = (1.0 + r2 / rh**2) ** -2
    k[r2 > (truncate * rh) ** 2] = 0.0
    k = k.reshape(2 * half + 1, oversample, 2 * half + 1, oversample).sum(axis=(1, 3))
    return k / k.sum()


@dataclass
class PatchData:
    """Stars of one patch, reduced to a map pixel and a CMD cell per star."""

    patch: Patch
    grid: CMDGrid
    ipix: np.ndarray  # flat map pixel, iy * n + ix
    icell: np.ndarray  # flat CMD cell, icolor * nm + imag
    coverage: np.ndarray  # [iy, ix], covered fraction of each map pixel

    @property
    def n_stars(self) -> int:
        return int(self.ipix.size)

    @property
    def area(self) -> float:
        """Covered area in deg^2."""
        return float(self.coverage.sum() * self.patch.pixel_area)

    def cmd_counts(self) -> np.ndarray:
        g = self.grid
        return np.bincount(self.icell, minlength=g.nc * g.nm).reshape(g.shape)

    def star_map(self, weights=None) -> np.ndarray:
        """Map of the stars, optionally weighted per CMD cell (``[icolor, imag]``)."""
        n = self.patch.n
        w = None if weights is None else np.asarray(weights).ravel()[self.icell]
        m = np.bincount(self.ipix, weights=w, minlength=n * n)
        return m.reshape(n, n).astype(np.float64)

    def background(self, **kw) -> BackgroundModel:
        """Background CMD measured on the whole patch."""
        return BackgroundModel.from_counts(self.cmd_counts(), self.area, self.grid, **kw)


def load_patch(
    lf: pl.LazyFrame | pl.DataFrame,
    patch: Patch,
    grid: CMDGrid,
    footprint: Footprint | None = None,
    lon: str = "ra",
    lat: str = "dec",
    color: str = "color",
    mag: str = "mag",
    selection: np.ndarray | None = None,
) -> PatchData:
    """Read the stars of ``patch`` from a catalogue and bin them.

    Parameters
    ----------
    lf
        Star catalogue with the star selection already applied.
    grid
        CMD grid; stars outside it are dropped.
    footprint
        Stars off the footprint are dropped and the coverage map is taken
        from it. Without one the patch is assumed to be fully covered.
    selection
        Optional boolean ``[icolor, imag]`` array (``SignalModel.selection``);
        stars in cells outside it are dropped.
    """
    xi, eta = tangent_expr(lon, lat, patch.lon0, patch.lat0)
    h = 0.5 * patch.n * patch.pixscale
    df = (
        lf.lazy()
        .filter(
            patch.select(lon, lat)
            & pl.col(color).is_between(*grid.color_range, closed="left")
            & pl.col(mag).is_between(*grid.mag_range, closed="left")
        )
        .select(
            xi.alias("_xi"),
            eta.alias("_eta"),
            pl.col(lon).alias("_lon"),
            pl.col(lat).alias("_lat"),
            pl.col(color).cast(pl.Float64).alias("_c"),
            pl.col(mag).cast(pl.Float64).alias("_m"),
        )
        .filter(pl.col("_xi").is_between(-h, h) & pl.col("_eta").is_between(-h, h))
        .collect()
    )
    ix, iy, inside = patch.pixel_index(df["_xi"].to_numpy(), df["_eta"].to_numpy())
    icell, in_grid = grid.index(df["_c"].to_numpy(), df["_m"].to_numpy())
    keep = inside & in_grid
    if selection is not None:
        keep &= np.asarray(selection, dtype=bool).ravel()[icell]
    if footprint is not None:
        keep &= footprint.contains(df["_lon"].to_numpy(), df["_lat"].to_numpy())
        coverage = footprint.coverage(patch)
    else:
        coverage = np.ones(patch.shape, dtype=np.float32)
    ipix = (iy * patch.n + ix)[keep]
    return PatchData(patch, grid, ipix, icell[keep], coverage)


def background_scale(wmap, coverage, e0: float, pixel_area: float, sigma_pix: float | None):
    """Local ratio of the observed to the expected weight map.

    Both maps are smoothed with a Gaussian of ``sigma_pix`` pixels. With
    ``sigma_pix`` of ``None`` the ratio is 1 everywhere.
    """
    if not sigma_pix:
        return np.ones(wmap.shape, dtype=float)
    num = gaussian_filter(np.asarray(wmap, dtype=float), sigma_pix, mode="constant")
    den = gaussian_filter(e0 * coverage * pixel_area, sigma_pix, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def significance(
    wmap: np.ndarray,
    w2map: np.ndarray,
    coverage: np.ndarray,
    e0: float,
    m2: float,
    kernels: list[np.ndarray],
    pixel_area: float,
    bg_sigma_pix: float | None = None,
    variance: str = "model",
    min_coverage: float = 0.5,
):
    """Score-test maps for one set of star weights.

    Parameters
    ----------
    wmap, w2map
        Maps of the summed weights and summed squared weights per pixel.
    coverage
        Covered fraction of each pixel.
    e0, m2
        Background expectation of the weight and of the squared weight per
        deg^2 (``sum b w dA`` and ``sum b w^2 dA`` over the CMD).
    kernels
        Unit-sum spatial kernels, one per size.
    bg_sigma_pix
        If given, the background level is rescaled locally: the ratio of the
        observed to the expected weight map, both smoothed with a Gaussian of
        this sigma (pixels). This absorbs gradients in the stellar density.
    variance
        ``"model"`` (from the background model), ``"empirical"`` (from the
        stars themselves) or ``"max"`` of the two.
    min_coverage
        Pixels where less than this fraction of the kernel is covered are NaN.

    Returns
    -------
    (z, richness, iscale)
        Best significance over the kernels, the richness estimate there and
        the index of the best kernel.
    """
    if variance not in ("model", "empirical", "max"):
        raise ValueError("variance must be 'model', 'empirical' or 'max'")
    scale = background_scale(wmap, coverage, e0, pixel_area, bg_sigma_pix)

    best_z = np.full(wmap.shape, -np.inf)
    best_r = np.zeros(wmap.shape)
    best_i = np.zeros(wmap.shape, dtype=np.int8)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(scale > 0, 1.0 / scale, np.nan)
    for i, k in enumerate(kernels):
        k2 = k * k
        kcov = fftconvolve(coverage, k, mode="same")
        # the local background is scale * b, so the weights become w / scale
        score = fftconvolve(wmap, k, mode="same") / pixel_area * inv - e0 * kcov
        var_model = m2 * fftconvolve(coverage, k2, mode="same") / pixel_area * inv
        if variance == "model":
            var = var_model
        else:
            var = fftconvolve(w2map, k2, mode="same") / pixel_area**2 * inv**2
            if variance == "max":
                var = np.maximum(var, var_model)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = score / np.sqrt(var)
            rich = score / var
        bad = ~np.isfinite(z) | (kcov < min_coverage) | ~(var > 0)
        z[bad] = -np.inf
        better = z > best_z
        best_z[better] = z[better]
        best_r[better] = rich[better]
        best_i[better] = i
    best_r[~np.isfinite(best_z)] = np.nan
    best_z[~np.isfinite(best_z)] = np.nan
    return best_z, best_r, best_i


def cell_weights(model: SignalModel, background: BackgroundModel, mu: float):
    """Weights ``w = u / b`` per CMD cell at ``mu``.

    Returns ``(w, e0, m2)``: the weights ``[icolor, imag]`` and the background
    expectation of the weight and of its square per deg^2.
    """
    b = background.density
    w = np.where(model.selection & (b > 0), model.pdf(mu) / b, 0.0)
    area = model.grid.cell_area
    return w, float((b * w).sum() * area), float((b * w * w).sum() * area)


@dataclass
class ScanResult:
    """Significance cube of one patch, indexed ``[imu, iy, ix]``."""

    patch: Patch
    mus: np.ndarray
    scales: np.ndarray  # half-light radii in degrees
    z: np.ndarray
    richness: np.ndarray
    iscale: np.ndarray
    coverage: np.ndarray
    data: PatchData | None = None
    model: SignalModel | None = None
    background: BackgroundModel | None = None
    bg_sigma: float | None = None

    def zmax(self) -> np.ndarray:
        """Best significance over distance modulus, ``[iy, ix]``."""
        with np.errstate(invalid="ignore"):
            out = np.nanmax(np.where(np.isfinite(self.z), self.z, -np.inf), axis=0)
        out[~np.isfinite(out)] = np.nan
        return out


def scan_patch(
    data: PatchData,
    model: SignalModel,
    mus,
    scales,
    background: BackgroundModel | None = None,
    bg_sigma: float | None = 0.5,
    variance: str = "model",
    min_coverage: float = 0.5,
) -> ScanResult:
    """Significance of a stellar population at every pixel, distance and size.

    Parameters
    ----------
    data
        Stars of the patch (``load_patch``).
    model
        Signal model; its grid must be the grid of ``data``.
    mus
        Distance moduli to scan.
    scales
        Plummer half-light radii to scan, in degrees.
    background
        Background CMD. Default: measured on the patch itself.
    bg_sigma
        Scale in degrees of the local rescaling of the background level
        (see ``significance``). ``None`` trusts the background model as is.
    variance, min_coverage
        See ``significance``.

    Notes
    -----
    ``z`` is Gaussian only when many stars contribute. With small kernels a
    few stars carry the sum and high values are more common than for a
    Gaussian. Use these maps to find peaks, and ``refine_candidates`` (the
    exact likelihood ratio) to decide which peaks are significant.
    """
    if model.grid != data.grid:
        raise ValueError("the model and the data use different CMD grids")
    patch = data.patch
    mus = np.atleast_1d(np.asarray(mus, dtype=float))
    scales = np.atleast_1d(np.asarray(scales, dtype=float))
    bg = background if background is not None else data.background()
    kernels = [plummer_kernel(s, patch.pixscale) for s in scales]
    sigma_pix = bg_sigma / patch.pixscale if bg_sigma else None

    shape = (mus.size, *patch.shape)
    z = np.full(shape, np.nan, dtype=np.float32)
    rich = np.full(shape, np.nan, dtype=np.float32)
    isc = np.zeros(shape, dtype=np.int8)
    for j, mu in enumerate(mus):
        w, e0, m2 = cell_weights(model, bg, mu)
        if e0 <= 0:
            continue
        wmap = data.star_map(w)
        w2map = data.star_map(w * w)
        z[j], rich[j], isc[j] = significance(
            wmap, w2map, data.coverage, e0, m2, kernels, patch.pixel_area,
            bg_sigma_pix=sigma_pix, variance=variance, min_coverage=min_coverage,
        )  # fmt: skip
    return ScanResult(patch, mus, scales, z, rich, isc, data.coverage, data, model, bg, bg_sigma)
