import xml.etree.ElementTree as ET

import numpy as np
import pytest

import genesis as gs

TOL_SINGLE = 5e-5
TOL_DOUBLE = 1e-9


def pytest_addoption(parser):
    parser.addoption("--backend", choices=("cpu", "gpu"), default="cpu", help="Default simulation backend.")
    parser.addoption("--vis", action="store_true", help="Open the interactive viewer.")


@pytest.fixture(scope="session")
def show_viewer(pytestconfig):
    return pytestconfig.getoption("--vis")


@pytest.fixture(scope="session")
def asset_tmp_path(tmp_path_factory):
    return tmp_path_factory.mktemp("assets")


@pytest.fixture
def backend(pytestconfig):
    return gs.cpu if pytestconfig.getoption("--backend") == "cpu" else gs.gpu


@pytest.fixture
def precision():
    return "64"


@pytest.fixture(autouse=True)
def initialize_genesis(request, backend, precision):
    if request.node.get_closest_marker("no_init") is not None:
        yield
        return
    try:
        device, *_ = gs.utils.get_device(backend)
    except gs.GenesisException:
        pytest.skip(f"Backend '{backend}' not available on this machine")
    if precision == "64" and device.type == "mps":
        pytest.skip("Metal backend does not support 64-bit precision required by IPCCoupler")
    gs.init(backend=backend, precision=precision, seed=0, logging_level="warning")
    yield
    gs.destroy()


@pytest.fixture
def tol():
    return TOL_DOUBLE if gs.np_float == np.float64 else TOL_SINGLE


@pytest.fixture
def xml_path(request, tmp_path, model_name):
    """The path of the model that the fixture named by 'model_name' generates, written as an MJCF or a URDF file."""
    model = request.getfixturevalue(model_name)
    path = tmp_path / f"{model_name}.{'urdf' if model.tag == 'robot' else 'xml'}"
    ET.ElementTree(model).write(path, encoding="utf-8", xml_declaration=True)
    return str(path)
