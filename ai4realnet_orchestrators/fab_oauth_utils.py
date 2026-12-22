from typing import Optional

from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session


def backend_application_flow(
        client_id='fab',
        client_secret='top-secret',
        token_url='http://localhost:8081/realms/flatland/protocol/openid-connect/token',
        timeout: Optional[float] = None,
):
    """
    Resource Owner Client Credentials Grant Type (grant_type=client_credentials) flow aka. Backend Application Flow.
    https://requests-oauthlib.readthedocs.io/en/latest/oauth2_workflow.html#backend-application-flow

    `timeout` (seconds) bounds the token request; None waits forever, as before.
    """
    # Create OAuth session
    client = BackendApplicationClient(client_id=client_id)
    oauth = OAuth2Session(client=client)
    # After user authorization, fetch token
    token = oauth.fetch_token(
        token_url,
        client_id=client_id,
        client_secret=client_secret,
        timeout=timeout,
    )
    return token
