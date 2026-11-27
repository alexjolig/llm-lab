"""Fetch pages from Confluence and convert them to plain text.

Uses the Confluence REST API v1 endpoint `/rest/api/content/search`, which is available on
both Confluence Cloud and Server/Data Center. Every selection (spaces, page ids, custom
query) is expressed as one CQL (Confluence Query Language) query, so there is a single
code path for fetching and paginating.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup

from config import settings


@dataclass
class ConfluencePage:
    """One Confluence page, already converted to plain text."""

    page_id: str      # Confluence content id (stable even if the page is renamed/moved)
    title: str        # page title (used for citations)
    space: str        # space key the page belongs to, e.g. "ENG"
    url: str          # link to open the page in the browser
    version: int      # page version number; increases on every edit
    text: str         # page body as plain text


# --- Query building ------------------------------------------------------------

def build_cql() -> str:
    """Turn the configured selection into a single CQL query.

    - If `cql` is configured, it is used as-is (advanced users).
    - Otherwise pages in any of `space_keys` OR with any of `page_ids` are selected.
    Returns "" when nothing is configured.
    """
    if settings.cql:
        return settings.cql

    conditions = []
    if settings.space_keys:
        # Quote space keys: CQL requires it for keys that are reserved words.
        keys = ", ".join(f'"{key}"' for key in settings.space_keys)
        conditions.append(f"space in ({keys})")
    if settings.page_ids:
        conditions.append(f"id in ({', '.join(settings.page_ids)})")

    if not conditions:
        return ""
    # Only real pages (not blog posts, attachments, comments).
    return f"type = page and ({' or '.join(conditions)})"


# --- HTTP ----------------------------------------------------------------------

def _session() -> requests.Session:
    """Create an HTTP session with the configured authentication."""
    if not settings.url:
        raise RuntimeError(
            "Confluence URL is not configured. Set RAG_CONFLUENCE_URL (env var or .env file)."
        )
    session = requests.Session()
    session.headers["Accept"] = "application/json"
    session.verify = settings.verify_ssl

    token = settings.api_token.get_secret_value()
    if settings.username:
        # Cloud (email + API token) or Server with username + password: HTTP Basic auth.
        session.auth = (settings.username, token)
    elif token:
        # Server/Data Center Personal Access Token.
        session.headers["Authorization"] = f"Bearer {token}"
    return session


def fetch_pages() -> Iterator[ConfluencePage]:
    """Yield every page matching the configured selection, following pagination.

    Raises on HTTP errors (bad credentials, unreachable server, invalid CQL...) so a
    failed fetch never looks like "Confluence has no pages".
    """
    cql = build_cql()
    if not cql:
        return

    session = _session()
    # First request: the search endpoint with our CQL. Expanding body.storage/version/space
    # returns the page content and metadata in the same response (no per-page requests).
    next_url = f"{settings.url}/rest/api/content/search"
    params = {
        "cql": cql,
        "limit": settings.page_batch_size,
        "expand": "body.storage,version,space",
    }
    fetched = 0

    while next_url:
        response = session.get(next_url, params=params, timeout=settings.request_timeout_seconds)
        response.raise_for_status()
        data = response.json()

        for raw in data.get("results", []):
            yield _to_page(raw)
            fetched += 1
            if settings.max_pages and fetched >= settings.max_pages:
                return

        # Confluence returns a relative link to the next page of results (if any).
        # It already contains all query parameters, so we don't send `params` again.
        next_link = data.get("_links", {}).get("next")
        next_url = f"{_site_root(data)}{next_link}" if next_link else None
        params = None


def _site_root(data: dict) -> str:
    """Base URL to prepend to relative `_links.next` links.

    Confluence includes `_links.base` (e.g. "https://x.atlassian.net/wiki"), but `next`
    links already start with the context path ("/wiki/rest/..." on Cloud), so we need
    the scheme+host only.
    """
    base = data.get("_links", {}).get("base") or settings.url
    match = re.match(r"^(https?://[^/]+)", base)
    return match.group(1) if match else base


def _to_page(raw: dict) -> ConfluencePage:
    """Convert one raw REST API result into a ConfluencePage."""
    webui = raw.get("_links", {}).get("webui", "")
    return ConfluencePage(
        page_id=str(raw["id"]),
        title=raw.get("title", ""),
        space=raw.get("space", {}).get("key", ""),
        url=f"{settings.url}{webui}" if webui else settings.url,
        version=int(raw.get("version", {}).get("number", 0)),
        text=storage_to_text(raw.get("body", {}).get("storage", {}).get("value", "")),
    )


# --- HTML -> text -------------------------------------------------------------

def storage_to_text(storage_html: str) -> str:
    """Convert Confluence "storage format" (XHTML with ac:/ri: macro tags) to plain text.

    - Macro parameters (e.g. a code block's language, panel colours) are dropped: they
      are configuration, not content.
    - Block elements are separated by newlines so paragraphs, list items and table
      cells don't run together.
    - Code inside code macros (CDATA sections) is kept.
    """
    if not storage_html:
        return ""
    soup = BeautifulSoup(storage_html, "html.parser")

    # Remove macro configuration such as <ac:parameter ac:name="language">java</ac:parameter>.
    for tag in soup.find_all("ac:parameter"):
        tag.decompose()

    # Join text pieces with newlines, then tidy whitespace.
    text = soup.get_text("\n")
    text = re.sub(r"[ \t]+", " ", text)          # collapse runs of spaces/tabs
    text = re.sub(r" *\n *", "\n", text)          # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)        # at most one blank line in a row
    return text.strip()
