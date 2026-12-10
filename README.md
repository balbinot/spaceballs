# spaceballs

Matched-filter search for single stellar populations (dwarf galaxies, star
clusters) in photometric survey catalogues, built on
[astro-polars](https://github.com/balbinot/astro-polars). Written for Euclid,
but nothing in it is specific to one survey.

The method follows the likelihood of
[ugali](https://github.com/DarkEnergySurvey/ugali), reorganised so that the
expensive part is a handful of FFTs per patch of sky:

1. Every star gets a weight `w = u / b`, where `u` is the density of member
   stars in the colour-magnitude diagram (isochrone + IMF + photometric
   errors) and `b` the density of field stars measured from the data.
2. The weighted star map is convolved with a Plummer profile. After
   subtracting the expected background this is the score of the ugali
   likelihood; divided by its standard deviation it is a significance `z` at
   every position, distance modulus and size.
3. Peaks of `z` are re-evaluated star by star with the exact likelihood
   ratio (`ts`, as in ugali), which stays valid when only a few stars
   contribute.

## Install

```
pip install astro-polars
pip install -e .
```

## Modules

| Module | Contents |
|---|---|
| `photometry` | `ErrorModel` (magnitude error vs magnitude, fitted or analytic), `Completeness` |
| `footprint` | `Footprint` (HEALPix coverage, masks, tiling into patches), `depth_map` |
| `projection` | `Patch` (tangent-plane map), gnomonic projection as Polars expressions |
| `isochrone` | `Isochrone`, `read_parsec`, Kroupa IMF |
| `signal` | `CMDGrid`, `SignalModel` (`u` on a grid, observable fraction, mass, magnitude) |
| `background` | `BackgroundModel` (`b` on the same grid) |
| `scan` | `load_patch`, `scan_patch`, `significance`, `plummer_kernel` |
| `candidates` | `find_candidates`, `refine_candidates`, `galaxy_significance`, `match_known` |
| `pipeline` | `SearchConfig`, `search_patch`, `search` |
| `simulate` | `simulate_object` (for injection tests), `simulate_field`, `toy_isochrone` |

## Example

```python
import numpy as np
import polars as pl
import astro_polars as ap
import spaceballs as sb

# catalogue with standard column names
cat = pl.scan_parquet("MER_parts_full/*.parquet").select(
    ra="RIGHT_ASCENSION", dec="DECLINATION",
    mag="mag_VIS", mag2="mag_H", magerr="magerr_VIS", magerr2="magerr_H",
    color="VIStoH", spread=pl.col("mag_VIS") - pl.col("mag_VIS_auto"),
)
stars = cat.filter(pl.col("spread").is_between(-0.1, 0.25))
gals = cat.filter(pl.col("spread") > 0.25)

# phase 0: errors, footprint, depth
err1 = sb.ErrorModel.fit(stars, "mag", "magerr")
err2 = sb.ErrorModel.fit(stars, "mag2", "magerr2")
fp = sb.Footprint.from_catalog(cat, nside=1024)
pix, depth = sb.depth_map(cat, "mag", "magerr", nside=128, snr=10)
fp = fp.require_depth(pix, depth, 128, limit=24.5)
fp = fp.mask_cone(80.89, -69.76, 12.0)            # LMC

# phase 1: signal model
iso = sb.read_parsec("isoc_-2.2_10.10.txt", "VISmag", "Hmag")
grid = sb.CMDGrid(color_range=(-1, 2), mag_range=(18, 24.5))
model = sb.SignalModel(iso, grid, err1, err2, mag2_max=23.5)

# phases 2-4: background, scan, candidates
cfg = sb.SearchConfig(mus=np.arange(16, 24.01, 0.2))
patches = fp.patches(nside=16, pad=1.0)
cands = sb.search(stars, model, patches, cfg, footprint=fp, galaxies=gals)
```

`stars` and `gals` may also be functions of the patch, so that only the files
that overlap it are read:

```python
def stars(patch):
    return ap.io.scan_hive("mer_hive/", cone=(patch.lon0, patch.lat0, patch.radius)).filter(...)
```

To look at one patch in detail:

```python
cands, res = sb.search_patch(stars, patches[0], model, cfg, footprint=fp, return_scan=True)
plt.imshow(res.zmax(), origin="lower", extent=res.patch.extent)
```

## Example notebooks

The notebooks in `examples/` run on simulated stars, with outputs included,
and need no survey data or isochrone files (`pip install -e ".[examples]"`).

| Notebook | Contents |
|---|---|
| [01_method_step_by_step](examples/01_method_step_by_step.ipynb) | One patch from catalogue to candidates: `u`, `b`, the weights, the score map, the scan, the exact likelihood ratio, membership |
| [02_survey_search](examples/02_survey_search.ipynb) | A survey-style run: error model, footprint with a hole and a shallow corner, tiling, `search`, a galaxy-cluster false positive, injection and recovery |
| [03_isochrone_families_and_streams](examples/03_isochrone_families_and_streams.ipynb) | Prototype of two extensions: a signal model over a range of metallicities, and oriented kernels for stellar streams |

`simulate_field`, `simulate_object` and `toy_isochrone` make the simulated
data. `toy_isochrone` is an analytic stand-in for a stellar model, for
examples and tests only.

## Candidate table

| Column | Meaning |
|---|---|
| `ra`, `dec` | position of the peak |
| `mu`, `distance_kpc` | best distance modulus |
| `rh_arcmin` | best Plummer half-light radius |
| `z` | significance from the fast map |
| `ts`, `sig` | exact likelihood ratio and its square root |
| `richness` | number of stars in the population (above the lowest isochrone mass) |
| `n_obs`, `stellar_mass`, `abs_mag` | observed member stars, stellar mass, absolute magnitude in the first band |
| `z_gal` | significance of a galaxy overdensity at the same place |
| `known`, `known_sep` | nearest known object, if a list was given |

## Assumptions to keep in mind

- The catalogue is treated as complete down to the faint limits of the CMD
  grid wherever the footprint says it is covered. Use `require_depth` to drop
  shallow regions, and `Completeness` for the star selection.
- The background CMD is measured on each patch and its level is rescaled
  locally on a scale of `bg_sigma` (0.5 degrees by default). Objects of that
  size or larger are partly subtracted.
- `z` assumes Gaussian statistics. Rank with `z`, decide with `ts`. The null
  distribution of `ts` on real data should still be checked with injection
  and empty-field tests.

## Other isochrone sources

`Isochrone.from_arrays(mag1, mag2, mini, mass=..., int_imf=..., label=...)`
accepts arrays from any isochrone library.

## Tests

```
pytest
```
