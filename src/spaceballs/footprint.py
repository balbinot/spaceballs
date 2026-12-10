"""Phase 0: survey footprint (coverage) and depth maps on HEALPix.

The footprint is the set of nested HEALPix pixels where the catalogue is
complete to the magnitude limits of the search. Pixels that are empty,
too shallow, or masked (known objects, bright stars) are left out, and the
same footprint is applied to both the stars and the model, so the expected
number of stars in the search kernel stays correct near edges and holes.
"""

from __future__ import annotations

from dataclasses import dataclass

import hpgeom
import numpy as np
import polars as pl
from astro_polars.healpix import cone_pixels, nside_to_order, pixel_area
from astro_polars.viz import healpix_map

from .projection import Patch, tangent_inverse

__all__ = ["Footprint", "depth_map"]


def depth_map(
    lf: pl.LazyFrame | pl.DataFrame,
    mag: str,
    magerr: str,
    nside: int = 256,
    snr: float = 10.0,
    lon: str = "ra",
    lat: str = "dec",
    min_count: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Limiting magnitude per HEALPix pixel.

    The depth is the median magnitude of sources whose signal-to-noise is
    within 10 per cent of ``snr`` (``magerr = 1.0857 / snr``).

    Returns
    -------
    (pixels, depth)
        Sorted nested pixel indices at ``nside`` and their depth. Pixels with
        fewer than ``min_count`` such sources are left out.
    """
    err = 2.5 / np.log(10.0) / snr
    sel = lf.lazy().filter(
        pl.col(magerr).is_between(err / 1.1, err * 1.1) & pl.col(mag).is_finite()
    )
    pix, n = healpix_map(sel, lon, lat, nside=nside, what="len", sparse=True)
    pix_d, depth = healpix_map(sel, lon, lat, nside=nside, what="median", z=mag, sparse=True)
    keep = np.isin(pix_d, pix[n >= min_count])
    return pix_d[keep], depth[keep]


@dataclass
class Footprint:
    """Sorted nested HEALPix pixels at ``nside`` that are usable for the search."""

    nside: int
    pixels: np.ndarray

    def __post_init__(self):
        nside_to_order(self.nside)
        self.pixels = np.unique(np.asarray(self.pixels, dtype=np.int64))

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_catalog(
        cls,
        lf: pl.LazyFrame | pl.DataFrame,
        lon: str = "ra",
        lat: str = "dec",
        nside: int = 1024,
        min_count: int = 1,
    ) -> Footprint:
        """Pixels that hold at least ``min_count`` catalogue sources.

        Use all detected sources (stars and galaxies) so the footprint traces
        the survey, not the stellar density. Choose ``nside`` so that a
        covered pixel holds several sources.
        """
        pix, n = healpix_map(lf, lon, lat, nside=nside, what="len", sparse=True)
        return cls(nside, pix[n >= min_count])

    def require_depth(self, pixels, depth, nside: int, limit: float) -> Footprint:
        """Keep only pixels whose depth (from ``depth_map``) reaches ``limit``.

        Pixels with no depth measurement are dropped.
        """
        shift = 2 * (nside_to_order(self.nside) - nside_to_order(nside))
        if shift < 0:
            raise ValueError("the depth map must not be finer than the footprint")
        good = np.asarray(pixels)[np.asarray(depth) >= limit]
        return Footprint(self.nside, self.pixels[np.isin(self.pixels >> shift, good)])

    def mask_cone(self, lon0: float, lat0: float, radius: float) -> Footprint:
        """Remove a cone of ``radius`` degrees (for example a known object)."""
        bad = cone_pixels(lon0, lat0, radius, self.nside, nest=True, inclusive=True)
        return Footprint(self.nside, self.pixels[~np.isin(self.pixels, bad)])

    # -- queries --------------------------------------------------------------
    @property
    def area(self) -> float:
        """Area in deg^2."""
        return self.pixels.size * pixel_area(self.nside)

    def contains(self, lon, lat) -> np.ndarray:
        """True where ``(lon, lat)`` in degrees falls on a footprint pixel."""
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        pix = hpgeom.angle_to_pixel(self.nside, lon.ravel(), lat.ravel(), nest=True)
        if self.pixels.size == 0:
            return np.zeros(lon.shape, dtype=bool)
        i = np.clip(np.searchsorted(self.pixels, pix), 0, self.pixels.size - 1)
        return (self.pixels[i] == pix).reshape(lon.shape)

    def coverage(self, patch: Patch, oversample: int = 2) -> np.ndarray:
        """Covered fraction (0 to 1) of every pixel of ``patch``."""
        xi, eta = patch.centers(oversample)
        lon, lat = tangent_inverse(xi, eta, patch.lon0, patch.lat0)
        inside = self.contains(lon, lat).astype(np.float32)
        n = patch.n
        return inside.reshape(n, oversample, n, oversample).mean(axis=(1, 3))

    def tiles(self, nside: int = 16, min_fraction: float = 0.0):
        """Coarse nested pixels at ``nside`` that overlap the footprint.

        Returns ``(pixels, covered_fraction)``.
        """
        shift = 2 * (nside_to_order(self.nside) - nside_to_order(nside))
        if shift < 0:
            raise ValueError("tile nside must not be finer than the footprint")
        pix, n = np.unique(self.pixels >> shift, return_counts=True)
        frac = n / float(4 ** (shift // 2))
        keep = frac > min_fraction
        return pix[keep], frac[keep]

    def patches(
        self,
        nside: int = 16,
        pad: float = 1.0,
        pixscale: float = 0.5 / 60.0,
        min_fraction: float = 0.0,
    ) -> list[Patch]:
        """Tangent-plane patches that tile the footprint, one per coarse pixel.

        Each patch covers its HEALPix tile plus ``pad`` degrees on every side,
        so kernels and the local background are complete at the tile edges.
        """
        pix, _ = self.tiles(nside, min_fraction)
        lon, lat = hpgeom.pixel_to_angle(nside, pix, nest=True)
        half = float(hpgeom.max_pixel_radius(nside)) + pad
        return [
            Patch(float(lo), float(la), half, pixscale, tile=(nside, int(p)))
            for lo, la, p in zip(lon, lat, pix)
        ]

    # -- io -------------------------------------------------------------------
    def save(self, path) -> None:
        np.savez_compressed(path, nside=self.nside, pixels=self.pixels)

    @classmethod
    def load(cls, path) -> Footprint:
        with np.load(path) as f:
            return cls(int(f["nside"]), f["pixels"])
