"""Phase 2: empirical background ``b(colour, mag)`` in stars per deg^2 per mag^2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .signal import CMDGrid

__all__ = ["BackgroundModel"]


@dataclass
class BackgroundModel:
    """Smoothed CMD density of the field stars in one region of sky."""

    grid: CMDGrid
    density: np.ndarray  # [icolor, imag], deg^-2 mag^-2
    area: float  # deg^2 it was measured on

    @classmethod
    def from_counts(
        cls,
        counts: np.ndarray,
        area: float,
        grid: CMDGrid,
        smooth: float = 1.0,
        floor_counts: float = 0.5,
    ) -> BackgroundModel:
        """Build from a CMD histogram ``counts[icolor, imag]`` over ``area`` deg^2.

        Parameters
        ----------
        smooth
            Gaussian smoothing in cells; lowers the noise of the estimate.
        floor_counts
            Lowest allowed value, in stars per cell over the whole area. Keeps
            the weights ``u / b`` finite in empty parts of the diagram.
        """
        if area <= 0:
            raise ValueError("the background area must be positive")
        c = np.asarray(counts, dtype=float).reshape(grid.shape)
        if smooth > 0:
            c = gaussian_filter(c, smooth, mode="nearest")
        c = np.maximum(c, floor_counts)
        return cls(grid, c / (area * grid.cell_area), float(area))

    @classmethod
    def from_stars(cls, color, mag, area: float, grid: CMDGrid, **kw) -> BackgroundModel:
        """Build from the colours and magnitudes of the stars in ``area`` deg^2."""
        flat, inside = grid.index(color, mag)
        counts = np.bincount(flat[inside], minlength=grid.nc * grid.nm)
        return cls.from_counts(counts, area, grid, **kw)
