import pytest

import spaceballs as sb


@pytest.fixture(scope="session")
def iso():
    return sb.toy_isochrone()


@pytest.fixture(scope="session")
def model(iso):
    grid = sb.CMDGrid((-0.5, 2.0), (18.0, 25.0), 0.05, 0.05)
    err = sb.ErrorModel.exponential(0.005, 27.0, 1.1)
    return sb.SignalModel(iso, grid, err, err, mag2_max=25.0)


def field_stars(n, half, grid, rng, lon0=50.0, lat0=-40.0):
    """Uniform field with a smooth CMD (more stars faint and red)."""
    return sb.simulate_field(n, half, grid, lon0, lat0, rng)
