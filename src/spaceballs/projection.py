"""Tangent-plane (gnomonic) projection and sky patches.

All angles are in degrees. ``xi`` increases to the east, ``eta`` to the north.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from astro_polars.sphere import in_cone

__all__ = ["Patch", "tangent_expr", "tangent_inverse", "tangent_plane"]


def tangent_expr(lon: str, lat: str, lon0: float, lat0: float) -> tuple[pl.Expr, pl.Expr]:
    """Polars expressions for the gnomonic coordinates ``(xi, eta)`` in degrees."""
    a = (pl.col(lon) - lon0).radians()
    d = pl.col(lat).radians()
    s0, c0 = np.sin(np.radians(lat0)), np.cos(np.radians(lat0))
    cosc = s0 * d.sin() + c0 * d.cos() * a.cos()
    xi = (d.cos() * a.sin() / cosc).degrees()
    eta = ((c0 * d.sin() - s0 * d.cos() * a.cos()) / cosc).degrees()
    return xi, eta


def tangent_plane(lon, lat, lon0: float, lat0: float):
    """Gnomonic projection of ``(lon, lat)`` around ``(lon0, lat0)`` (numpy)."""
    a = np.radians(np.asarray(lon, dtype=float) - lon0)
    d = np.radians(np.asarray(lat, dtype=float))
    s0, c0 = np.sin(np.radians(lat0)), np.cos(np.radians(lat0))
    cosc = s0 * np.sin(d) + c0 * np.cos(d) * np.cos(a)
    xi = np.cos(d) * np.sin(a) / cosc
    eta = (c0 * np.sin(d) - s0 * np.cos(d) * np.cos(a)) / cosc
    return np.degrees(xi), np.degrees(eta)


def tangent_inverse(xi, eta, lon0: float, lat0: float):
    """Inverse gnomonic projection: ``(xi, eta)`` in degrees to ``(lon, lat)``."""
    x = np.radians(np.asarray(xi, dtype=float))
    y = np.radians(np.asarray(eta, dtype=float))
    s0, c0 = np.sin(np.radians(lat0)), np.cos(np.radians(lat0))
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    lat = np.arcsin(np.clip(np.cos(c) * (s0 + y * c0), -1.0, 1.0))
    lon = lon0 + np.degrees(np.arctan2(x, c0 - y * s0))
    return np.mod(lon, 360.0), np.degrees(lat)


@dataclass
class Patch:
    """A square tangent-plane map centred on ``(lon0, lat0)``.

    Parameters
    ----------
    lon0, lat0
        Tangent point in degrees.
    half_size
        Half the side of the map in degrees.
    pixscale
        Pixel size in degrees.
    tile
        Optional ``(nside, pixel)`` of the nested HEALPix tile this patch
        serves; used to keep each detection in one patch only.
    """

    lon0: float
    lat0: float
    half_size: float
    pixscale: float = 0.5 / 60.0
    tile: tuple[int, int] | None = None

    @property
    def n(self) -> int:
        return int(np.ceil(2.0 * self.half_size / self.pixscale))

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.n)

    @property
    def pixel_area(self) -> float:
        """Pixel area in deg^2."""
        return self.pixscale**2

    @property
    def extent(self) -> list[float]:
        """``[xi0, xi1, eta0, eta1]`` for ``imshow(origin="lower")``."""
        h = 0.5 * self.n * self.pixscale
        return [-h, h, -h, h]

    @property
    def radius(self) -> float:
        """Radius in degrees of a cone that contains the whole patch."""
        return 0.5 * self.n * self.pixscale * np.sqrt(2.0) * 1.02

    def select(self, lon: str = "ra", lat: str = "dec") -> pl.Expr:
        """Boolean expression: a cheap cone pre-selection for this patch."""
        return in_cone(lon, lat, self.lon0, self.lat0, self.radius)

    def pixel_index(self, xi, eta):
        """Map pixel ``(ix, iy)`` and an ``inside`` mask for tangent coordinates."""
        h = 0.5 * self.n * self.pixscale
        ix = np.floor((np.asarray(xi) + h) / self.pixscale).astype(np.int64)
        iy = np.floor((np.asarray(eta) + h) / self.pixscale).astype(np.int64)
        inside = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return ix, iy, inside

    def centers(self, oversample: int = 1):
        """Tangent coordinates of the pixel (or sub-pixel) centres, as 2D arrays."""
        m = self.n * oversample
        h = 0.5 * self.n * self.pixscale
        v = -h + (np.arange(m) + 0.5) * self.pixscale / oversample
        return np.meshgrid(v, v)  # xi[iy, ix], eta[iy, ix]

    def pixel_lonlat(self, ix, iy):
        """Sky position of the centre of map pixel ``(ix, iy)``."""
        h = 0.5 * self.n * self.pixscale
        xi = -h + (np.asarray(ix) + 0.5) * self.pixscale
        eta = -h + (np.asarray(iy) + 0.5) * self.pixscale
        return tangent_inverse(xi, eta, self.lon0, self.lat0)
