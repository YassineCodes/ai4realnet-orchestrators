import socket
import time

import pytest
import requests

from ai4realnet_orchestrators.fab_oauth_utils import backend_application_flow


def test_backend_application_flow_timeout(monkeypatch):
    """A Keycloak that accepts the connection but never answers is cut off after `timeout` seconds."""
    # oauthlib refuses plain http otherwise
    monkeypatch.setenv("OAUTHLIB_INSECURE_TRANSPORT", "1")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    try:
        start = time.time()
        with pytest.raises(requests.exceptions.Timeout):
            backend_application_flow("client", "secret", f"http://127.0.0.1:{server.getsockname()[1]}/token", timeout=0.5)
        assert 0.4 < time.time() - start < 10
    finally:
        server.close()
