"""Tests for rag/confluence_client.py. HTTP is faked, so no Confluence server is needed."""

from unittest.mock import MagicMock

import pytest
import requests
from pydantic import SecretStr

from config import settings
from rag import confluence_client
from rag.confluence_client import ConfluencePage, build_cql, fetch_pages, storage_to_text


# --- build_cql -----------------------------------------------------------------

def test_build_cql_empty_when_nothing_selected(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "space_keys", [])
    assert build_cql() == ""


def test_build_cql_spaces(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "space_keys", ["ENG", "HR"])
    assert build_cql() == 'type = page and (space in ("ENG", "HR"))'


def test_build_cql_page_ids(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "space_keys", [])
    monkeypatch.setattr(settings, "page_ids", ["1", "2"])
    assert build_cql() == "type = page and (id in (1, 2))"


def test_build_cql_spaces_or_page_ids(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "page_ids", ["7"])
    assert build_cql() == 'type = page and (space in ("ENG") or id in (7))'


def test_custom_cql_replaces_selection(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "cql", "ancestor = 42")
    assert build_cql() == "ancestor = 42"


# --- _session (authentication) -----------------------------------------------

def test_session_requires_url(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "url", "")
    with pytest.raises(RuntimeError, match="RAG_CONFLUENCE_URL"):
        confluence_client._session()


def test_session_uses_bearer_token_without_username(tmp_config):
    session = confluence_client._session()
    assert session.headers["Authorization"] == "Bearer secret-token"
    assert session.auth is None


def test_session_uses_basic_auth_with_username(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "username", "me@example.com")
    session = confluence_client._session()
    assert session.auth == ("me@example.com", "secret-token")
    assert "Authorization" not in session.headers


def test_session_without_credentials_is_anonymous(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "api_token", SecretStr(""))
    session = confluence_client._session()
    assert session.auth is None
    assert "Authorization" not in session.headers


def test_session_respects_verify_ssl(tmp_config, monkeypatch):
    monkeypatch.setattr(settings, "verify_ssl", False)
    assert confluence_client._session().verify is False


# --- fetch_pages ---------------------------------------------------------------

def _raw_page(page_id, title="T", version=1, body="<p>Hello</p>", space="ENG"):
    """A result item shaped like the Confluence REST API response."""
    return {
        "id": page_id,
        "title": title,
        "space": {"key": space},
        "version": {"number": version},
        "body": {"storage": {"value": body}},
        "_links": {"webui": f"/spaces/{space}/pages/{page_id}"},
    }


def _response(results, next_link=None, base="https://wiki.example.com"):
    resp = MagicMock()
    resp.json.return_value = {
        "results": results,
        "_links": {"base": base, **({"next": next_link} if next_link else {})},
    }
    return resp


@pytest.fixture
def fake_http(monkeypatch):
    """Replace the HTTP session; tests set `session.get.side_effect` to scripted responses."""
    session = MagicMock()
    monkeypatch.setattr(confluence_client, "_session", lambda: session)
    return session


def test_fetch_pages_nothing_selected_makes_no_requests(tmp_config, monkeypatch, fake_http):
    monkeypatch.setattr(settings, "space_keys", [])
    assert list(fetch_pages()) == []
    fake_http.get.assert_not_called()


def test_fetch_pages_converts_results(tmp_config, fake_http):
    fake_http.get.side_effect = [_response([_raw_page("10", "Guide", 3, "<p>Hi <b>there</b></p>")])]

    pages = list(fetch_pages())

    assert pages == [
        ConfluencePage(
            page_id="10",
            title="Guide",
            space="ENG",
            url="https://wiki.example.com/spaces/ENG/pages/10",
            version=3,
            text="Hi\nthere",
        )
    ]
    # First request goes to the search endpoint with our CQL and expansions.
    args, kwargs = fake_http.get.call_args
    assert args[0] == "https://wiki.example.com/rest/api/content/search"
    assert kwargs["params"] == {
        "cql": build_cql(),
        "limit": settings.page_batch_size,
        "expand": "body.storage,version,space",
    }
    assert kwargs["timeout"] == settings.request_timeout_seconds


def test_fetch_pages_follows_pagination(tmp_config, fake_http):
    fake_http.get.side_effect = [
        _response([_raw_page("1")], next_link="/wiki/rest/api/content/search?cursor=abc",
                  base="https://x.atlassian.net/wiki"),
        _response([_raw_page("2")]),
    ]

    pages = list(fetch_pages())

    assert [p.page_id for p in pages] == ["1", "2"]
    second_call = fake_http.get.call_args_list[1]
    # The relative next link is joined to scheme+host (it already contains /wiki).
    assert second_call.args[0] == "https://x.atlassian.net/wiki/rest/api/content/search?cursor=abc"
    assert second_call.kwargs["params"] is None


def test_fetch_pages_respects_max_pages(tmp_config, monkeypatch, fake_http):
    monkeypatch.setattr(settings, "max_pages", 2)
    fake_http.get.side_effect = [
        _response([_raw_page("1"), _raw_page("2"), _raw_page("3")], next_link="/next"),
    ]
    assert [p.page_id for p in fetch_pages()] == ["1", "2"]
    assert fake_http.get.call_count == 1  # didn't fetch the next batch


def test_fetch_pages_raises_on_http_error(tmp_config, fake_http):
    resp = MagicMock()
    resp.raise_for_status.side_effect = requests.HTTPError("401 Unauthorized")
    fake_http.get.return_value = resp
    with pytest.raises(requests.HTTPError):
        list(fetch_pages())


def test_to_page_handles_missing_optional_fields(tmp_config):
    page = confluence_client._to_page({"id": 5})
    assert page == ConfluencePage(
        page_id="5", title="", space="", url="https://wiki.example.com", version=0, text=""
    )


def test_site_root_falls_back_to_configured_url(tmp_config, monkeypatch):
    assert confluence_client._site_root({}) == "https://wiki.example.com"
    monkeypatch.setattr(settings, "url", "not-a-url")
    assert confluence_client._site_root({}) == "not-a-url"


# --- storage_to_text -----------------------------------------------------------

def test_storage_to_text_empty():
    assert storage_to_text("") == ""


def test_storage_to_text_separates_blocks_and_cells():
    html = "<h1>Title</h1><p>First   para</p><ul><li>one</li><li>two</li></ul>" \
           "<table><tr><td>a</td><td>b</td></tr></table>"
    assert storage_to_text(html) == "Title\nFirst para\none\ntwo\na\nb"


def test_storage_to_text_drops_macro_parameters_but_keeps_code():
    html = (
        '<ac:structured-macro ac:name="code">'
        '<ac:parameter ac:name="language">python</ac:parameter>'
        "<ac:plain-text-body><![CDATA[print('hi')]]></ac:plain-text-body>"
        "</ac:structured-macro>"
    )
    text = storage_to_text(html)
    assert "print('hi')" in text
    assert "python" not in text


def test_storage_to_text_limits_blank_lines():
    assert storage_to_text("<p>a</p>\n\n\n\n<p>b</p>") == "a\n\nb"
