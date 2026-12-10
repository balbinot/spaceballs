"""Phase 0: photometric error model and selection completeness."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

__all__ = ["Completeness", "ErrorModel"]


@dataclass
class ErrorModel:
    """Magnitude error as a function of magnitude, ``sigma(m)``.

    Tabulated and linearly interpolated; constant outside the tabulated
    range and never below ``floor``.
    """

    mag: np.ndarray
    sigma: np.ndarray
    floor: float = 0.0
    ceiling: float = 1.0

    def __call__(self, m):
        s = np.interp(np.asarray(m, dtype=float), self.mag, self.sigma)
        return np.clip(s, self.floor, self.ceiling)

    @classmethod
    def exponential(cls, a: float, m0: float, scale: float, mag_range=(10.0, 30.0), **kw):
        """``sigma(m) = a + exp((m - m0) / scale)``."""
        m = np.arange(mag_range[0], mag_range[1] + 0.05, 0.05)
        return cls(m, a + np.exp((m - m0) / scale), **kw)

    @classmethod
    def fit(
        cls,
        lf: pl.LazyFrame | pl.DataFrame,
        mag: str,
        magerr: str,
        mag_range: tuple[float, float] = (16.0, 27.0),
        step: float = 0.25,
        min_count: int = 20,
        **kw,
    ):
        """Median ``magerr`` in bins of ``mag``, measured from a catalogue.

        The curve is forced to be non-decreasing with magnitude.
        """
        lo, hi = mag_range
        t = (
            lf.lazy()
            .filter(
                pl.col(mag).is_between(lo, hi, closed="left")
                & pl.col(magerr).is_finite()
                & (pl.col(magerr) > 0)
            )
            .group_by(((pl.col(mag) - lo) / step).floor().cast(pl.Int32).alias("_b"))
            .agg(pl.col(magerr).median().alias("s"), pl.len().alias("n"))
            .filter(pl.col("n") >= min_count)
            .sort("_b")
            .collect()
        )
        if t.height < 2:
            raise ValueError("not enough data to fit the error model")
        m = lo + (t["_b"].to_numpy() + 0.5) * step
        s = np.maximum.accumulate(t["s"].to_numpy().astype(float))
        return cls(m, s, **kw)


@dataclass
class Completeness:
    """Fraction of true member stars that pass the catalogue selection, vs magnitude."""

    mag: np.ndarray
    fraction: np.ndarray

    def __call__(self, m):
        return np.clip(np.interp(np.asarray(m, dtype=float), self.mag, self.fraction), 0.0, 1.0)

    @classmethod
    def constant(cls, value: float = 1.0):
        return cls(np.array([0.0, 40.0]), np.array([value, value]))

    @classmethod
    def from_selection(
        cls,
        lf: pl.LazyFrame | pl.DataFrame,
        reference: pl.Expr,
        selected: pl.Expr,
        mag: str,
        mag_range: tuple[float, float] = (16.0, 27.0),
        step: float = 0.25,
        min_count: int = 50,
    ):
        """Fraction of ``reference`` objects that also pass ``selected``, per magnitude bin.

        ``reference`` should pick a sample of secure stars by a method that
        does not depend on the selection being tested (for example stars from
        a deeper or higher-resolution catalogue, or injected point sources).
        """
        lo, hi = mag_range
        t = (
            lf.lazy()
            .filter(reference & pl.col(mag).is_between(lo, hi, closed="left"))
            .group_by(((pl.col(mag) - lo) / step).floor().cast(pl.Int32).alias("_b"))
            .agg(selected.mean().alias("f"), pl.len().alias("n"))
            .filter(pl.col("n") >= min_count)
            .sort("_b")
            .collect()
        )
        if t.height < 1:
            raise ValueError("no reference objects in the magnitude range")
        return cls(lo + (t["_b"].to_numpy() + 0.5) * step, t["f"].to_numpy().astype(float))
