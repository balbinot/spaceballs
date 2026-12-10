import numpy as np
import pytest

import spaceballs as sb


def toy_isochrone():
    """A main sequence, turn-off and giant branch, roughly like an old population."""
    mini = np.concatenate([np.linspace(0.1, 0.78, 60), np.linspace(0.781, 0.80, 40)])
    ms = mini <= 0.78
    mag1 = np.where(ms, 4.0 - 9.0 * np.log10(mini / 0.78), 4.0 - (mini - 0.78) / 0.02 * 6.5)
    color = np.where(
        ms, 0.45 + 1.2 * (0.78 - mini), 0.45 + 0.6 * (np.clip(mini - 0.78, 0, None) / 0.02) ** 1.5
    )
    label = np.where(ms, 1, 3)
    return sb.Isochrone(mag1, mag1 - color, mini, label=label)


@pytest.fixture(scope="session")
def iso():
    return toy_isochrone()


@pytest.fixture(scope="session")
def model(iso):
    grid = sb.CMDGrid((-0.5, 2.0), (18.0, 25.0), 0.05, 0.05)
    err = sb.ErrorModel.exponential(0.005, 27.0, 1.1)
    return sb.SignalModel(iso, grid, err, err, mag2_max=25.0)


def field_stars(n, half, grid, rng, lon0=50.0, lat0=-40.0):
    """Uniform field with a smooth CMD (more stars faint and red)."""
    import polars as pl

    xi = rng.uniform(-half, half, n)
    eta = rng.uniform(-half, half, n)
    ra, dec = sb.tangent_inverse(xi, eta, lon0, lat0)
    mag = grid.mag_range[0] + (grid.mag_range[1] - grid.mag_range[0]) * rng.random(n) ** 0.5
    color = rng.normal(0.8, 0.5, n)
    return pl.DataFrame({"ra": ra, "dec": dec, "color": color, "mag": mag})
