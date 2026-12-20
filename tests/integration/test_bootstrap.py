import pytest
from hubclient.auth import headers, xsrf_cookie
from hubclient.http import HttpClient
from hubclient.transport import ConnectionTransport

from tests.support.fake_jupyter import TOKEN, XSRF

pytestmark = pytest.mark.integration


def client_for(service):
    return HttpClient(
        transport=ConnectionTransport(ssl_context=service.client_ssl_context, timeout=2)
    )


async def test_direct_get_uses_real_tls_and_base_path(fake_jupyter):
    response = await client_for(fake_jupyter).request(
        "GET",
        fake_jupyter.base_url + "/",
        {"Authorization": f"token {TOKEN}"},
    )

    assert response.status == 200
    event = fake_jupyter.transcript.http[-1]
    assert event.method == "GET"
    assert event.path == "/user/test/"


async def test_xsrf_cookie_is_fetched_from_the_configured_base_path(fake_jupyter):
    assert await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, TOKEN) == XSRF
    event = fake_jupyter.transcript.http[-1]
    assert event.path == "/user/test/"
    assert event.headers["Authorization"] == f"token {TOKEN}"


async def test_xsrf_follows_one_redirect(fake_jupyter):
    fake_jupyter.reset({"redirects": 1})

    assert await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, TOKEN) == XSRF
    assert [event.path for event in fake_jupyter.transcript.http] == ["/user/test/", "/user/test/"]


async def test_xsrf_rejects_redirect_limit(fake_jupyter):
    fake_jupyter.reset({"redirects": 4})

    with pytest.raises(RuntimeError, match="_xsrf"):
        await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, TOKEN)


async def test_xsrf_rejects_a_response_without_cookie(fake_jupyter):
    fake_jupyter.reset({"missing_xsrf": True})

    with pytest.raises(RuntimeError, match="_xsrf"):
        await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, TOKEN)


async def test_invalid_token_is_rejected_during_xsrf_bootstrap(fake_jupyter):
    fake_jupyter.reset({"require_root_token": True})
    with pytest.raises(RuntimeError, match="HTTP 403"):
        await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, "invalid")


async def test_forced_403_is_reported_by_auth_flow(fake_jupyter):
    fake_jupyter.reset({"root_status": 403})
    with pytest.raises(RuntimeError, match="HTTP 403"):
        await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, TOKEN)


async def test_server_500_is_reported_by_auth_flow(fake_jupyter):
    fake_jupyter.reset({"root_status": 500})
    with pytest.raises(RuntimeError, match="HTTP 500"):
        await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, TOKEN)


async def test_cookie_attributes_are_available_to_the_auth_flow(fake_jupyter):
    response = await client_for(fake_jupyter).request(
        "GET", fake_jupyter.base_url + "/", {"Authorization": f"token {TOKEN}"}
    )

    assert response.headers["set-cookie"] == [f"_xsrf={XSRF}; Path=/"]


async def test_token_is_sent_in_authorization_header(fake_jupyter):
    await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, TOKEN)

    event = fake_jupyter.transcript.http[-1]
    assert event.headers["Authorization"] == f"token {TOKEN}"


async def test_token_is_never_added_to_request_url(fake_jupyter):
    await xsrf_cookie(client_for(fake_jupyter), fake_jupyter.base_url, TOKEN)

    assert all("token=" not in event.path for event in fake_jupyter.transcript.http)


async def test_post_request_keeps_cookie_and_xsrf_separate(fake_jupyter):
    response = await client_for(fake_jupyter).request(
        "POST",
        fake_jupyter.base_url + "/api/terminals",
        {**headers(TOKEN, XSRF), "X-XSRFToken": XSRF},
        b"{}",
    )

    assert response.status == 200
    event = fake_jupyter.transcript.http[-1]
    assert event.headers["Cookie"] == f"_xsrf={XSRF}"
    assert event.headers["X-XSRFToken"] == XSRF
