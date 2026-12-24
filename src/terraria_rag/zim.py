"""Thin libzim adapters: scan an archive and read article HTML.

The objects passed in are duck-typed to keep unit tests independent of a real
ZIM file: an archive exposes ``iter_by_path()`` and entries expose ``path``,
``title``, ``is_redirect``, ``get_redirect_entry()`` and ``get_item()``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunking import article_title_from_path, is_in_scope_path


@dataclass(frozen=True)
class ZimScan:
    pages: dict[str, object]
    redirects: tuple[tuple[str, str], ...]
    total_entries: int
    redirect_entries: int


def title_for_entry(entry) -> str:
    """Return the display title for a ZIM entry, falling back to its path."""
    title = (getattr(entry, "title", "") or "").strip()
    if title:
        return title
    return article_title_from_path(getattr(entry, "path", "") or "")


def _source_in_scope(entry, title: str) -> bool:
    path = getattr(entry, "path", "") or ""
    return is_in_scope_path(path) or is_in_scope_path(title)


def scan_archive(archive) -> ZimScan:
    """Collect in-scope non-redirect pages and in-scope-source redirects."""
    pages: dict[str, object] = {}
    redirects: list[tuple[str, str]] = []
    total_entries = 0
    redirect_entries = 0

    for entry in archive.iter_by_path():
        total_entries += 1
        title = title_for_entry(entry)
        is_redirect = bool(getattr(entry, "is_redirect", False))
        if is_redirect:
            redirect_entries += 1
            if not title or not _source_in_scope(entry, title):
                continue
            try:
                target = entry.get_redirect_entry()
            except (KeyError, RuntimeError, ValueError):
                target = None
            if target is None:
                continue
            target_title = title_for_entry(target)
            if target_title and title != target_title:
                redirects.append((title, target_title))
            continue

        if not title or not _source_in_scope(entry, title):
            continue
        pages.setdefault(title, entry)

    return ZimScan(
        pages=pages,
        redirects=tuple(sorted(set(redirects))),
        total_entries=total_entries,
        redirect_entries=redirect_entries,
    )


def read_entry_html(entry) -> str:
    """Read an article entry's HTML content as UTF-8 text."""
    item = entry.get_item()
    content = bytes(item.content)
    return content.decode("utf-8", errors="replace")
