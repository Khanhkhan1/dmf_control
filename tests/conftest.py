import pytest

from dmf_control.config import load_adjacency, load_chip_profile


@pytest.fixture(scope="session")
def profile():
    return load_chip_profile()


@pytest.fixture(scope="session")
def electrodes(profile):
    return {e["id"]: (e["x_mm"], e["y_mm"]) for e in profile["electrodes"]}


@pytest.fixture(scope="session")
def adjacency(profile):
    return load_adjacency(profile)
