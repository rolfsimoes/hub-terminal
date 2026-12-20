import pytest

from tests.support.fake_jupyter import FakeJupyterService
from tests.support.fake_socks5 import FakeSocks5Server


@pytest.fixture(scope="session")
def fake_jupyter():
    service = FakeJupyterService(base_path="/user/test")
    service.start()
    try:
        yield service
    finally:
        service.stop()


@pytest.fixture(scope="session")
def fake_socks():
    service = FakeSocks5Server()
    service.start()
    try:
        yield service
    finally:
        service.stop()


@pytest.fixture(autouse=True)
def reset_integration_scenario(request):
    if request.node.get_closest_marker("integration") is None:
        yield
        return
    fake_jupyter = request.getfixturevalue("fake_jupyter")
    fake_socks = request.getfixturevalue("fake_socks")
    fake_jupyter.reset()
    fake_socks.reset()
    fake_jupyter.wait_idle()
    yield
    fake_jupyter.wait_idle()
    fake_socks.wait_idle()
    assert fake_jupyter.pending_tasks == []
