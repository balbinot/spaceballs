"""spaceballs: matched-filter search for stellar systems in photometric surveys.

Built on astro-polars. The steps, in order:

- ``ErrorModel``, ``Completeness``, ``Footprint``, ``depth_map``, ``Patch``:
  survey inputs (errors, completeness, coverage, depth, projection).
- ``Isochrone``, ``read_parsec``, ``CMDGrid``, ``SignalModel``: the density of
  member stars in the colour-magnitude diagram at each distance.
- ``BackgroundModel``: the density of field stars in the same diagram.
- ``load_patch``, ``scan_patch``: significance of a population at every
  position, distance and size.
- ``find_candidates``, ``refine_candidates``, ``galaxy_significance``,
  ``match_known``: candidates and their exact likelihood ratio.
- ``search``, ``search_patch``: all of the above over many patches.
"""

from .background import BackgroundModel
from .candidates import (
    add_map_value,
    find_candidates,
    galaxy_significance,
    match_known,
    refine_candidates,
)
from .footprint import Footprint, depth_map
from .isochrone import Isochrone, kroupa_cumulative, read_parsec
from .photometry import Completeness, ErrorModel
from .pipeline import SearchConfig, search, search_patch
from .projection import Patch, tangent_expr, tangent_inverse, tangent_plane
from .scan import (
    PatchData,
    ScanResult,
    background_scale,
    cell_weights,
    load_patch,
    plummer_kernel,
    scan_patch,
    significance,
)
from .signal import CMDGrid, SignalModel
from .simulate import plummer_offsets, simulate_field, simulate_object, toy_isochrone

__version__ = "0.1.0"

__all__ = [
    "BackgroundModel",
    "CMDGrid",
    "Completeness",
    "ErrorModel",
    "Footprint",
    "Isochrone",
    "Patch",
    "PatchData",
    "ScanResult",
    "SearchConfig",
    "SignalModel",
    "add_map_value",
    "background_scale",
    "cell_weights",
    "depth_map",
    "find_candidates",
    "galaxy_significance",
    "kroupa_cumulative",
    "load_patch",
    "match_known",
    "plummer_kernel",
    "plummer_offsets",
    "read_parsec",
    "refine_candidates",
    "scan_patch",
    "search",
    "search_patch",
    "significance",
    "simulate_field",
    "simulate_object",
    "tangent_expr",
    "tangent_inverse",
    "tangent_plane",
    "toy_isochrone",
]  # fmt: skip
