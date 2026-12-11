import numpy as np
import polars as pl
import pytest
from conftest import field_stars

import spaceballs as sb

LON0, LAT0 = 50.0, -40.0


def test_projection_roundtrip():
    rng = np.random.default_rng(0)
    xi, eta = rng.uniform(-3, 3, 100), rng.uniform(-3, 3, 100)
    for lon0, lat0 in [(10.0, 0.0), (359.5, -70.0), (120.0, 85.0)]:
        lon, lat = sb.tangent_inverse(xi, eta, lon0, lat0)
        x2, y2 = sb.tangent_plane(lon, lat, lon0, lat0)
        assert np.allclose(x2, xi, atol=1e-9) and np.allclose(y2, eta, atol=1e-9)
        df = pl.DataFrame({"ra": lon, "dec": lat})
        ex, ey = sb.tangent_expr("ra", "dec", lon0, lat0)
        out = df.select(ex.alias("x"), ey.alias("y"))
        assert np.allclose(out["x"], xi, atol=1e-9) and np.allclose(out["y"], eta, atol=1e-9)


def test_patch_pixels():
    p = sb.Patch(LON0, LAT0, 1.0, 1.0 / 60)
    assert p.shape == (120, 120)
    lon, lat = p.pixel_lonlat(60, 60)
    xi, eta = sb.tangent_plane(lon, lat, LON0, LAT0)
    ix, iy, inside = p.pixel_index(xi, eta)
    assert (ix, iy, bool(inside)) == (60, 60, True)


def test_kroupa_and_sampling(iso):
    n = sb.kroupa_cumulative(np.array([0.08, 0.5, 1.0, 10.0]))
    assert n[0] == 0 and np.all(np.diff(n) > 0)
    _, m, w, mass = iso.sample(0.02, 0.02)
    assert np.isclose(w.sum(), np.diff(iso.int_imf).sum())
    assert np.all(np.abs(np.diff(m)) < 0.2)
    assert 0.1 < (w * mass).sum() / w.sum() < 0.8


def test_read_parsec(tmp_path, iso):
    path = tmp_path / "iso.txt"
    rows = []
    for age in (10.0, 10.1):
        for i in range(iso.mini.size):
            rows.append(
                f"0.0001 -2.2 {age} {iso.mini[i]:.6f} {iso.int_imf[i]:.8f} {iso.mass[i]:.4f} "
                f"{iso.label[i]} {iso.mag1[i]:.4f} {iso.mag2[i]:.4f}"
            )
        rows.append(f"0.0001 -2.2 {age} 0.81 {iso.int_imf[-1] + 1e-4:.8f} 0.5 9 12.0 13.0")
    path.write_text(
        "# test\n# Zini MH logAge Mini int_IMF Mass label VISmag Hmag\n" + "\n".join(rows) + "\n"
    )
    got = sb.read_parsec(path, log_age=10.1)
    assert got.mini.size == iso.mini.size  # post-AGB row dropped, one age only
    assert np.allclose(got.mag1, iso.mag1, atol=1e-4)
    with pytest.raises(ValueError):
        sb.read_parsec(path, band1="nope")


def test_signal_model(model):
    f = [model.observable_fraction(mu) for mu in (16.0, 18.0, 20.0, 22.0)]
    assert all(0 < x < 1 for x in f)
    assert f[1] > f[2] > f[3]  # fewer stars observable further away
    # draws follow the pdf
    mu = 19.0
    color, mag = model.draw(2e5, mu, rng=1)
    assert abs(color.size / 2e5 - model.observable_fraction(mu)) < 0.01
    flat, inside = model.grid.index(color, mag)
    assert inside.all()
    h = np.bincount(flat, minlength=model.grid.nc * model.grid.nm).reshape(model.grid.shape)
    expect = model.pdf(mu) * model.grid.cell_area * 2e5
    # compare coarse marginals
    hm, em = h.sum(axis=0).reshape(-1, 10).sum(axis=1), expect.sum(axis=0).reshape(-1, 10).sum(1)
    ok = em > 200
    assert np.allclose(hm[ok], em[ok], rtol=0.1)
    assert model.stellar_mass(1000.0) > 0 and np.isfinite(model.absolute_magnitude(1000.0))


def test_error_model_and_completeness():
    rng = np.random.default_rng(2)
    mag = rng.uniform(18, 26, 50000)
    true = 0.01 + np.exp((mag - 26.5) / 1.0)
    df = pl.DataFrame({"m": mag, "e": true * rng.lognormal(0, 0.1, mag.size)})
    em = sb.ErrorModel.fit(df, "m", "e", (18, 26))
    assert np.allclose(em(np.array([20.0, 24.0])), 0.01 + np.exp(np.array([20.0, 24.0]) - 26.5),
                       rtol=0.15)  # fmt: skip
    df = df.with_columns(star=pl.lit(True), sel=pl.col("m") < 24)
    comp = sb.Completeness.from_selection(df, pl.col("star"), pl.col("sel"), "m", (18, 26))
    assert comp(20.0) == 1.0 and comp(25.5) == 0.0


def test_footprint():
    rng = np.random.default_rng(3)
    patch = sb.Patch(LON0, LAT0, 1.5, 1.0 / 60)
    grid = sb.CMDGrid()
    df = field_stars(300000, 1.5, grid, rng)
    df = df.with_columns(magerr=0.1 * 10 ** (0.4 * (pl.col("mag") - 24.0)))
    fp = sb.Footprint.from_catalog(df, nside=512)
    assert 0.8 * 9 < fp.area < 1.3 * 9
    assert fp.contains(LON0, LAT0) and not fp.contains(LON0 + 90, LAT0)
    pix, depth = sb.depth_map(df, "mag", "magerr", nside=64, snr=10)
    assert np.allclose(depth, 24.0 + 2.5 * np.log10(1.0857), atol=0.1)
    assert fp.require_depth(pix, depth, 64, 23.0).pixels.size > 0
    assert fp.require_depth(pix, depth, 64, 26.0).pixels.size == 0
    holed = fp.mask_cone(LON0, LAT0, 0.3)
    assert not holed.contains(LON0, LAT0)
    cov = holed.coverage(patch)
    assert cov[patch.n // 2, patch.n // 2] == 0 and cov[patch.n // 4, patch.n // 4] == 1
    patches = fp.patches(nside=16, pad=0.5)
    assert patches and all(p.tile[0] == 16 for p in patches)


@pytest.fixture(scope="module")
def field(model):
    rng = np.random.default_rng(4)
    return field_stars(400000, 2.0, model.grid, rng)


def test_null_is_calibrated(model, field):
    patch = sb.Patch(LON0, LAT0, 2.0, 0.5 / 60)
    data = sb.load_patch(field, patch, model.grid, selection=model.selection)
    res = sb.scan_patch(data, model, [19.0, 21.0], [3 / 60, 8 / 60])
    for j in range(2):
        # one kernel at a time, away from the patch edges
        single = sb.scan_patch(data, model, [res.mus[j]], [4 / 60])
        z = single.z[0][60:-60, 60:-60]
        assert abs(np.nanmean(z)) < 0.25
        assert 0.75 < np.nanstd(z) < 1.25
    # peaks of the fast map are not significant in the exact likelihood ratio
    cands = sb.refine_candidates(sb.find_candidates(res, 4.0), res)
    assert cands.height == 0 or cands["ts"].max() < 25


def test_recovers_injected_object(model, field):
    mu, rh, rich = 20.0, 3.0 / 60, 4000.0
    lon0, lat0 = sb.tangent_inverse(0.4, -0.3, LON0, LAT0)
    obj = sb.simulate_object(model, float(lon0), float(lat0), mu, rich, rh, rng=5)
    assert 50 < obj.height < 2000
    stars = pl.concat([field, obj])
    patch = sb.Patch(LON0, LAT0, 2.0, 0.5 / 60)
    cfg = sb.SearchConfig(mus=np.arange(18.0, 22.01, 0.25), scales=np.array([1.5, 3, 6]) / 60)
    cands, res = sb.search_patch(stars, patch, model, cfg, return_scan=True)
    assert res.z.shape == (cfg.mus.size, *patch.shape)
    assert cands.height >= 1
    best = cands.row(0, named=True)
    sep = np.hypot((best["ra"] - lon0) * np.cos(np.radians(lat0)), best["dec"] - lat0)
    assert sep < 1.5 / 60
    assert abs(best["mu"] - mu) <= 0.5
    assert best["z"] > 8 and best["ts"] > 64 and np.isclose(best["sig"], np.sqrt(best["ts"]))
    assert 0.4 * rich < best["richness"] < 2.0 * rich
    assert np.isfinite(best["stellar_mass"]) and np.isfinite(best["abs_mag"])
    # galaxies and known objects
    gal = field.sample(50000, seed=1)
    cands2 = sb.search_patch(stars, patch, model, cfg, galaxies=gal)
    assert abs(cands2["z_gal"][0]) < 4
    known = pl.DataFrame({"ra": [float(lon0)], "dec": [float(lat0)], "name": ["fake"]})
    m = sb.match_known(cands2, known, 0.1)
    assert m["known"][0] == "fake"
    out = sb.search(stars, model, [patch], cfg, known=known)
    assert out["known"][0] == "fake"


def test_simulators(model):
    lo, hi = sb.toy_isochrone(-2.0), sb.toy_isochrone(-1.0)
    assert np.all(np.diff(lo.mini) > 0) and np.all(np.diff(hi.mini) > 0)
    assert hi.color[59] > lo.color[59] and hi.mag1[59] > lo.mag1[59]  # redder, fainter turn-off
    df = sb.simulate_field(2000, 1.0, model.grid, LON0, LAT0, rng=0)
    assert df.columns == ["ra", "dec", "color", "mag"] and df.height == 2000
    xi, eta = sb.tangent_plane(df["ra"].to_numpy(), df["dec"].to_numpy(), LON0, LAT0)
    assert np.abs(xi).max() <= 1.0 and np.abs(eta).max() <= 1.0
    assert df["mag"].min() >= model.grid.mag_range[0] and df["mag"].max() <= model.grid.mag_range[1]
