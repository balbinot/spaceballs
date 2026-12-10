"""Run the search over many patches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Union

import hpgeom
import numpy as np
import polars as pl

from .candidates import (
    add_map_value,
    find_candidates,
    galaxy_significance,
    match_known,
    refine_candidates,
)
from .footprint import Footprint
from .projection import Patch
from .scan import load_patch, scan_patch
from .signal import SignalModel

__all__ = ["SearchConfig", "search", "search_patch"]

Catalog = Union[pl.LazyFrame, pl.DataFrame, Callable[[Patch], pl.LazyFrame]]


@dataclass
class SearchConfig:
    """Settings of the search.

    ``lon``, ``lat``, ``color`` and ``mag`` are the catalogue column names.
    ``mus`` are the distance moduli and ``scales`` the Plummer half-light
    radii in degrees. Peaks of the significance maps above ``threshold`` are
    re-evaluated with the exact likelihood ratio and kept when their test
    statistic exceeds ``ts_threshold`` (25 is about 5 sigma). The remaining
    options are passed to ``scan_patch`` and ``find_candidates``.
    """

    lon: str = "ra"
    lat: str = "dec"
    color: str = "color"
    mag: str = "mag"
    mus: np.ndarray = field(default_factory=lambda: np.arange(16.0, 24.01, 0.2))
    scales: np.ndarray = field(default_factory=lambda: np.array([1.0, 2.0, 4.0, 8.0, 16.0]) / 60.0)
    threshold: float = 4.5
    ts_threshold: float = 25.0
    bg_sigma: float | None = 0.5
    variance: str = "model"
    min_coverage: float = 0.5
    min_pixels: int = 1
    min_stars: int = 100
    known_radius: float = 0.2


def _frame(cat: Catalog, patch: Patch) -> pl.LazyFrame:
    return cat(patch).lazy() if callable(cat) else cat.lazy()


def search_patch(
    stars: Catalog,
    patch: Patch,
    model: SignalModel,
    config: SearchConfig | None = None,
    footprint: Footprint | None = None,
    galaxies: Catalog | None = None,
    return_scan: bool = False,
):
    """Scan one patch and return its candidates (and the cube if asked).

    ``stars`` and ``galaxies`` are catalogues with the selections applied, or
    functions that take the patch and return such a catalogue (so that only
    the files that overlap the patch are read, for example with
    ``astro_polars.io.scan_hive(root, cone=(patch.lon0, patch.lat0, patch.radius))``).
    """
    cfg = config or SearchConfig()
    cols = {"lon": cfg.lon, "lat": cfg.lat, "color": cfg.color, "mag": cfg.mag}
    data = load_patch(
        _frame(stars, patch), patch, model.grid, footprint, selection=model.selection, **cols
    )
    if data.n_stars < cfg.min_stars or data.area <= 0:
        return (None, None) if return_scan else None
    result = scan_patch(
        data, model, cfg.mus, cfg.scales,
        bg_sigma=cfg.bg_sigma, variance=cfg.variance,
        min_coverage=cfg.min_coverage,
    )  # fmt: skip
    cands = find_candidates(result, cfg.threshold, model, cfg.min_pixels)
    cands = refine_candidates(cands, result).filter(pl.col("ts") >= cfg.ts_threshold)
    if galaxies is not None:
        gal = load_patch(_frame(galaxies, patch), patch, model.grid, footprint, **cols)
        if gal.n_stars > 0 and gal.area > 0:
            zgal = galaxy_significance(gal, cfg.scales, cfg.bg_sigma, cfg.min_coverage)
            cands = add_map_value(cands, zgal, "z_gal")
    if "z_gal" not in cands.columns:
        cands = cands.with_columns(z_gal=pl.lit(None, dtype=pl.Float64))
    cands = cands.with_columns(patch_ra=pl.lit(patch.lon0), patch_dec=pl.lit(patch.lat0))
    return (cands, result) if return_scan else cands


def search(
    stars: Catalog,
    model: SignalModel,
    patches: list[Patch],
    config: SearchConfig | None = None,
    footprint: Footprint | None = None,
    galaxies: Catalog | None = None,
    known: pl.DataFrame | None = None,
    progress: Callable | None = None,
) -> pl.DataFrame:
    """Scan a list of patches and return one table of candidates.

    Patches made by ``Footprint.patches`` overlap; a candidate is kept only
    in the patch whose HEALPix tile contains its peak. ``known`` is a table
    of known objects (columns ``ra``, ``dec``, ``name``) to flag matches.
    ``progress`` can be ``tqdm``.
    """
    cfg = config or SearchConfig()
    out = []
    for patch in progress(patches) if progress else patches:
        cands = search_patch(stars, patch, model, cfg, footprint, galaxies)
        if cands is None or cands.height == 0:
            continue
        if patch.tile is not None:
            nside, pix = patch.tile
            own = hpgeom.angle_to_pixel(
                nside, cands["ra"].to_numpy(), cands["dec"].to_numpy(), nest=True
            )
            cands = cands.filter(pl.Series(own == pix))
        out.append(cands)
    if not out:
        return pl.DataFrame()
    res = pl.concat(out).sort("ts", descending=True)
    if known is not None:
        res = match_known(res, known, cfg.known_radius)
    return res
