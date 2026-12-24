"""HTML cleanup, sectioning, chunking, and wiki URL construction.

Pure functions: no I/O, no GPU, no ZIM dependency. The parse notebook streams
entries from libzim and feeds each article's HTML to ``parse_page``.

Design notes
------------
* Wiki footnote markers (``sup.reference``) are stripped here so they cannot be
  confused with the ``[n]`` citation markers the generation model must emit.
* Infobox tables are kept (they carry stats); navboxes, galleries, edit links,
  and excluded sections (Trivia, History, ...) are dropped.
* Every chunk starts with ``[Page: X | Section: Y]`` and ``token_count`` is
  computed *after* that header is prepended, so context-budget math is exact.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from urllib.parse import quote, unquote

from bs4 import BeautifulSoup, NavigableString, Tag

from .aliases import build_lexical_text
from .config import (
    CHUNKING,
    EXCLUDED_SECTIONS,
    NAMESPACE_ALLOWLIST,
    NAMESPACE_DENYLIST,
    ChunkingConfig,
)

TokenCounter = Callable[[str], int]

WIKI_BASE_URL = "https://terraria.wiki.gg/wiki/"

# Only these characters stay literal in a wiki URL; everything else (including
# apostrophes, spaces, '#', '?', '%', and non-ASCII) is percent-encoded.
_URL_SAFE = "/:(),!$&*;=@~-._"

_IMAGE_EXT_RE = re.compile(r"\.(?:png|gif|jpe?g|svg|webp)$", re.IGNORECASE)
_VERSION_SUFFIX_RE = re.compile(r"\s+version$", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

BLOCK_TAGS = ("h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "dl", "table", "pre")

# Elements removed before sectioning.
_REMOVE_SELECTORS = (
    "script",
    "style",
    "noscript",
    "link",
    "meta",
    "iframe",
    "audio",
    "video",
    "figure",
    ".mw-editsection",
    ".mw-jump-link",
    ".toc",
    ".toctitle",
    ".navbox",
    ".navbox-styles",
    ".vertical-navbox",
    ".navbox-inner",
    ".mw-references-wrap",
    ".mw-cite-backlink",
    "sup.reference",
    ".reference",
    ".gallery",
    ".thumb",
    ".printfooter",
    ".catlinks",
    ".ambox",
    ".mbox",
    ".messagebox",
)

# ZIM paths from mwoffliner may prefix articles with "A/".
_ARTICLE_PATH_PREFIXES = ("A/",)

# Non-article ZIM entries (images, media, styles) that would otherwise look
# like mainspace titles. Confirm the actual layout in Phase 1's inspection.
_NON_ARTICLE_PATH_PREFIXES = ("I/", "M/", "H/", "C/", "W/", "-/")

_MEDIA_EXT_RE = re.compile(
    r"\.(?:png|jpe?g|gif|svg|webp|ico|css|js|json|ogg|oga|mp3|webm|mp4|woff2?|ttf)$",
    re.IGNORECASE,
)

_INTRODUCTION = "Introduction"


# ---------------------------------------------------------------------------
# Paths and URLs
# ---------------------------------------------------------------------------


def article_title_from_path(path: str) -> str:
    """Return the wiki title for a ZIM entry path (strips a leading ``A/``)."""
    p = unquote(path).strip().lstrip("/")
    for prefix in _ARTICLE_PATH_PREFIXES:
        if p.startswith(prefix):
            p = p[len(prefix) :]
            break
    return p.replace("_", " ")


def is_in_scope_path(path: str) -> bool:
    """True for mainspace and ``Guide:`` articles, False for other namespaces/media."""
    raw = unquote(path).strip().lstrip("/")
    if raw.startswith(_NON_ARTICLE_PATH_PREFIXES) or raw.startswith("_"):
        return False
    title = article_title_from_path(path)
    if not title or title.startswith("_"):
        return False
    if _MEDIA_EXT_RE.search(title):
        return False
    # Translation, generated-template, and other wiki subpages contain slash
    # titles (e.g. ``Bestiary/ja``, ``Accessories/row``). They are not part of
    # the English article corpus and can be extremely large.
    if "/" in title:
        return False
    if ":" in title:
        namespace = title.split(":", 1)[0].strip()
        if namespace in NAMESPACE_DENYLIST:
            return False
        if namespace in NAMESPACE_ALLOWLIST:
            return bool(title.split(":", 1)[1].strip())
        # An unknown prefix is not a namespace we want (media, meta, etc.).
        return False
    return True


def build_url(title_or_path: str) -> str:
    """Build the canonical wiki.gg URL for a page title or ZIM path."""
    title = article_title_from_path(title_or_path).strip().replace(" ", "_")
    return WIKI_BASE_URL + quote(title, safe=_URL_SAFE)


def namespace_for_title(title: str) -> str:
    """Return the lowercase metadata namespace for a page title.

    In-scope mainspace pages are ``main`` and ``Guide:`` pages are ``guide``.
    Other prefixes are returned lowercased so validation can reject them.
    """
    if ":" not in title:
        return "main"
    prefix = title.split(":", 1)[0].strip()
    if prefix in NAMESPACE_ALLOWLIST:
        return prefix.casefold()
    return prefix.casefold()


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    text: str
    kind: str = "prose"  # "prose" | "table"


@dataclass
class Section:
    title: str
    blocks: list[Block] = field(default_factory=list)
    path: tuple[str, ...] = ()


@dataclass(frozen=True)
class Chunk:
    page_title: str
    section_title: str
    url: str
    text: str
    token_count: int
    section_path: tuple[str, ...] = ()
    chunk_type: str = "prose"
    chunk_index: int = 0
    namespace: str = "main"
    aliases: tuple[str, ...] = ()
    lexical_text: str = ""
    content_hash: str = ""
    chunk_id: str = ""
    source_path: str = ""

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "page_title": self.page_title,
            "namespace": self.namespace,
            "section_title": self.section_title,
            "section_path": list(self.section_path),
            "chunk_type": self.chunk_type,
            "chunk_index": self.chunk_index,
            "url": self.url,
            "text": self.text,
            "token_count": self.token_count,
            "char_count": len(self.text),
            "content_hash": self.content_hash,
            "aliases": list(self.aliases),
            "lexical_text": self.lexical_text,
            "source_path": self.source_path,
        }


def assign_row_ids(
    chunks: Sequence[Chunk],
    start: int = 0,
    *,
    snapshot: str = "",
) -> list[dict]:
    """Convert chunks to parquet-ready records with contiguous ``row_id``."""
    records = []
    for offset, chunk in enumerate(chunks):
        record = {"row_id": start + offset}
        record.update(chunk.to_dict())
        record["snapshot"] = snapshot
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# Inline text helpers
# ---------------------------------------------------------------------------


def _clean_label(raw: str) -> str:
    label = raw.replace("_", " ").strip()
    label = _IMAGE_EXT_RE.sub("", label).strip()
    label = _VERSION_SUFFIX_RE.sub("", label).strip()
    return _WS_RE.sub(" ", label)


def _collapse(text: str) -> str:
    return _WS_RE.sub(" ", text.replace("\xa0", " ")).strip()


def _inline_text(node: Tag) -> str:
    """Flatten a node to text, preserving icon alt/title labels as ``[Label]``."""
    parts: list[str] = []
    for child in node.descendants:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag):
            if child.name == "br":
                parts.append(" ")
            elif child.name == "img":
                label = _clean_label(str(child.get("alt") or child.get("title") or ""))
                if label:
                    parts.append(f"[{label}]")
            elif child.name in ("span", "abbr") and child.get("title"):
                # Icon-only span whose label lives in the title attribute.
                if child.get_text(strip=True):
                    continue
                if any(
                    _clean_label(str(img.get("alt") or img.get("title") or ""))
                    for img in child.find_all("img")
                ):
                    continue
                label = _clean_label(str(child["title"]))
                if label:
                    parts.append(f"[{label}]")
    return _collapse("".join(parts))


def _block_text(el: Tag, config: ChunkingConfig) -> str:
    if el.name in ("ul", "ol"):
        items = []
        for li in el.find_all("li", recursive=False):
            text = _inline_text(li)
            if text:
                items.append(text)
        return config.list_separator.join(items)
    if el.name == "dl":
        out: list[str] = []
        for child in el.find_all(["dt", "dd"], recursive=False):
            text = _inline_text(child)
            if not text:
                continue
            if child.name == "dd" and out:
                out[-1] = out[-1] + config.field_separator + text
            else:
                out.append(text)
        return config.list_separator.join(out)
    if el.name == "pre":
        lines = [_collapse(line) for line in el.get_text().splitlines()]
        return "\n".join(line for line in lines if line)
    return _inline_text(el)


# ---------------------------------------------------------------------------
# Table serialization
# ---------------------------------------------------------------------------


def _own_rows(table: Tag) -> list[Tag]:
    """Rows belonging directly to ``table`` (excluding nested tables)."""
    return [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]


def _row_cells(tr: Tag) -> list[Tag]:
    return tr.find_all(["th", "td"], recursive=False)


def _row_to_line(tr: Tag) -> tuple[str, bool, int]:
    cells = _row_cells(tr)
    texts = [_inline_text(cell) for cell in cells]
    if not any(texts):
        return "", False, 0
    all_th = bool(cells) and all(cell.name == "th" for cell in cells)
    return " | ".join(text for text in texts if text), all_th, len(cells)


def _split_text_by_words(
    text: str,
    count_tokens: TokenCounter,
    max_tokens: int,
) -> list[str]:
    """Greedily split one long line into whitespace-preserving token-ish pieces."""
    pieces: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for word in text.split():
        word_tokens = max(1, count_tokens(word))
        if buf and buf_tokens + word_tokens + 1 > max_tokens:
            pieces.append(" ".join(buf))
            buf = []
            buf_tokens = 0
        if word_tokens > max_tokens:
            # Extremely long unbroken token: split conservatively by chars.
            chunk_size = max(1, max_tokens)
            if buf:
                pieces.append(" ".join(buf))
                buf = []
                buf_tokens = 0
            for start in range(0, len(word), chunk_size):
                piece = word[start : start + chunk_size]
                if piece:
                    pieces.append(piece)
            continue
        buf.append(word)
        buf_tokens += word_tokens + 1
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def _table_blocks(
    table: Tag,
    count_tokens: TokenCounter,
    config: ChunkingConfig,
) -> list[Block]:
    """Serialize a table to pipe-delimited lines, splitting by rows.

    The header row is repeated at the top of every split chunk; rows are never
    split. Nested tables are not flattened in v1.
    """
    rows = _own_rows(table)
    parsed = [_row_to_line(tr) for tr in rows]
    parsed = [row for row in parsed if row[0]]
    if not parsed:
        return []

    prefix: list[str] = []
    caption = table.find("caption", recursive=False)
    if caption is not None:
        caption_text = _inline_text(caption)
        if caption_text:
            prefix.append(f"Table: {caption_text}")

    header_line: str | None = None
    data_lines: list[str]
    first_line, first_all_th, first_cell_count = parsed[0]
    if first_cell_count >= 2 and first_all_th:
        header_line = first_line
        data_lines = [line for line, _, _ in parsed[1:]]
        prefix.append(header_line)
    else:
        data_lines = [line for line, _, _ in parsed]

    max_tokens = config.table_max_tokens

    def emit(lines: list[str]) -> None:
        text = "\n".join(lines).strip()
        if text:
            blocks.append(Block(text=text, kind="table"))

    blocks: list[Block] = []
    prefix_tokens = count_tokens("\n".join(prefix)) if prefix else 0
    current: list[str] = list(prefix)
    current_tokens = prefix_tokens

    for line in data_lines:
        if count_tokens(line) > max_tokens:
            # Only split pathological single rows; keep normal rows intact even
            # if prefix + row slightly overshoots the table token target.
            budget = max(1, max_tokens - prefix_tokens - 1)
            pieces = _split_text_by_words(line, count_tokens, budget)
        else:
            pieces = [line]
        for piece in pieces:
            piece_tokens = max(1, count_tokens(piece))
            has_data = len(current) > len(prefix)
            if has_data and current_tokens + piece_tokens > max_tokens:
                emit(current)
                current = list(prefix)
                current_tokens = prefix_tokens
            current.append(piece)
            current_tokens += piece_tokens + 1

    emit(current)
    return blocks


# ---------------------------------------------------------------------------
# HTML -> sections
# ---------------------------------------------------------------------------


def _clean_root(soup: BeautifulSoup) -> Tag:
    root = soup.select_one(".mw-parser-output")
    if root is None:
        root = soup.body if soup.body is not None else soup
    for selector in _REMOVE_SELECTORS:
        for node in root.select(selector):
            node.decompose()
    return root


def _has_block_ancestor(el: Tag, root: Tag) -> bool:
    parent = el.parent
    while parent is not None and parent is not root:
        if isinstance(parent, Tag) and parent.name in BLOCK_TAGS:
            return True
        parent = parent.parent
    return False


def _iter_blocks(root: Tag) -> Iterable[Tag]:
    for el in root.find_all(BLOCK_TAGS):
        if _has_block_ancestor(el, root):
            continue
        yield el


def html_to_sections(
    html: str,
    *,
    count_tokens: TokenCounter,
    config: ChunkingConfig = CHUNKING,
) -> list[Section]:
    """Clean wiki HTML and group block text under heading paths."""
    soup = BeautifulSoup(html, "lxml")
    root = _clean_root(soup)

    sections: list[Section] = []
    heading_stack: list[tuple[int, str]] = []
    current = Section(_INTRODUCTION, path=(_INTRODUCTION,))
    skip_level: int | None = None

    def flush() -> None:
        nonlocal current
        if current.blocks:
            sections.append(current)
        current = Section(current.title, path=current.path)

    for el in _iter_blocks(root):
        if el.name in ("h2", "h3", "h4", "h5", "h6"):
            level = int(el.name[1])
            text = _inline_text(el)
            flush()

            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is not None:
                continue

            if not text:
                continue
            normalized = text.strip().rstrip(":").strip().lower()
            if normalized in EXCLUDED_SECTIONS:
                skip_level = level
                heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                continue

            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, text))
            current = Section(
                " / ".join(t for _, t in heading_stack),
                path=tuple(t for _, t in heading_stack),
            )
            continue

        if skip_level is not None:
            continue

        if el.name == "table":
            current.blocks.extend(_table_blocks(el, count_tokens, config))
            continue

        text = _block_text(el, config)
        if text:
            current.blocks.append(Block(text=text, kind="prose"))

    flush()
    return sections


# ---------------------------------------------------------------------------
# Stub merging and chunk assembly
# ---------------------------------------------------------------------------


def _blocks_tokens(blocks: Sequence[Block], count_tokens: TokenCounter) -> int:
    if not blocks:
        return 0
    return sum(max(1, count_tokens(b.text)) for b in blocks) + 2 * (len(blocks) - 1)


def _merge_stub_sections(
    sections: Sequence[Section],
    count_tokens: TokenCounter,
    config: ChunkingConfig,
) -> list[Section]:
    """Fold tiny non-intro sections into the next section (or previous if last)."""
    result: list[Section] = []
    pending: list[Block] = []

    for section in sections:
        blocks = pending + list(section.blocks)
        pending = []
        if not blocks:
            continue

        is_small = _blocks_tokens(blocks, count_tokens) < config.stub_section_tokens
        if is_small and section.title != _INTRODUCTION:
            pending = blocks
            continue

        path = section.path or (section.title,)
        result.append(Section(section.title, blocks, path=path))

    if pending:
        if result:
            result[-1] = Section(
                result[-1].title,
                result[-1].blocks + pending,
                path=result[-1].path,
            )
        else:
            result.append(Section(_INTRODUCTION, pending, path=(_INTRODUCTION,)))

    return result


def _split_oversized_block(
    block: Block,
    count_tokens: TokenCounter,
    *,
    max_tokens: int,
) -> list[Block]:
    """Split a single oversized prose/list/table block before chunk assembly."""
    if max_tokens <= 0 or count_tokens(block.text) <= max_tokens:
        return [block]
    pieces: list[str] = []
    for line in block.text.splitlines() or [block.text]:
        if not line.strip():
            continue
        if count_tokens(line) <= max_tokens:
            pieces.append(line)
        else:
            pieces.extend(_split_text_by_words(line, count_tokens, max_tokens))
    return [Block(text=piece, kind=block.kind) for piece in pieces if piece.strip()]


def _split_block_segments(
    blocks: Sequence[Block],
    count_tokens: TokenCounter,
    config: ChunkingConfig,
) -> list[tuple[str, str]]:
    """Split blocks into ``(body, chunk_type)`` segments in rank order."""
    expanded_blocks: list[Block] = []
    for block in blocks:
        if block.kind == "table":
            # Table blocks are already split by ``_table_blocks`` with header
            # rows repeated; do not break them apart line-by-line here.
            expanded_blocks.append(block)
        else:
            expanded_blocks.extend(
                _split_oversized_block(
                    block, count_tokens, max_tokens=config.max_tokens
                )
            )

    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_kinds: list[str] = []
    buf_tokens = 0

    def flush() -> None:
        nonlocal buf, buf_kinds, buf_tokens
        if buf:
            kind = buf_kinds[0] if len(set(buf_kinds)) == 1 else "mixed"
            segments.append(("\n\n".join(buf), kind))
        buf = []
        buf_kinds = []
        buf_tokens = 0

    for block in expanded_blocks:
        text = block.text.strip()
        if not text:
            continue
        block_tokens = max(1, count_tokens(text))
        if buf and buf_tokens + block_tokens > config.max_tokens:
            flush()
        buf.append(text)
        buf_kinds.append(block.kind)
        buf_tokens += block_tokens + 2
        if buf_tokens >= config.min_tokens:
            flush()
    flush()

    # Fold a short trailing body into the previous one when it still fits.
    if len(segments) > 1:
        last_text, last_kind = segments[-1]
        if count_tokens(last_text) < config.min_tokens:
            merged = segments[-2][0] + "\n\n" + last_text
            if count_tokens(merged) <= config.max_tokens:
                merged_kind = segments[-2][1] if segments[-2][1] == last_kind else "mixed"
                segments[-2:] = [(merged, merged_kind)]

    return segments


def _split_into_bodies(
    blocks: Sequence[Block],
    count_tokens: TokenCounter,
    config: ChunkingConfig,
) -> list[str]:
    return [body for body, _ in _split_block_segments(blocks, count_tokens, config)]


def _chunk_section(
    section: Section,
    page_title: str,
    url: str,
    count_tokens: TokenCounter,
    config: ChunkingConfig,
) -> list[Chunk]:
    header = config.header_template.format(
        page_title=page_title, section_title=section.title
    )
    section_path = section.path or tuple(
        part.strip() for part in section.title.split(" / ") if part.strip()
    )
    chunks = []
    for body, chunk_type in _split_block_segments(
        section.blocks, count_tokens, config
    ):
        text = f"{header}\n\n{body}"
        chunks.append(
            Chunk(
                page_title=page_title,
                section_title=section.title,
                url=url,
                text=text,
                token_count=count_tokens(text),
                section_path=section_path,
                chunk_type=chunk_type,
            )
        )
    return chunks


def parse_page(
    html: str,
    page_title: str,
    *,
    count_tokens: TokenCounter,
    url: str | None = None,
    config: ChunkingConfig = CHUNKING,
    aliases: Sequence[str] = (),
    source_path: str = "",
    namespace: str | None = None,
) -> list[Chunk]:
    """Parse one article's HTML into ready-to-embed chunks with stable IDs."""
    if url is None:
        url = build_url(page_title)
    sections = html_to_sections(html, count_tokens=count_tokens, config=config)
    sections = _merge_stub_sections(sections, count_tokens, config)
    raw_chunks: list[Chunk] = []
    for section in sections:
        raw_chunks.extend(
            _chunk_section(section, page_title, url, count_tokens, config)
        )

    namespace_value = namespace or namespace_for_title(page_title)
    normalized_aliases = tuple(
        alias for alias in dict.fromkeys(a.strip() for a in aliases) if alias
    )
    finalized: list[Chunk] = []
    for index, chunk in enumerate(raw_chunks):
        content_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        id_source = (
            f"{chunk.page_title}\0{chunk.section_title}\0{index}\0{content_hash}"
        )
        chunk_id = "chunk_" + hashlib.sha1(
            id_source.encode("utf-8")
        ).hexdigest()[:20]
        finalized.append(
            replace(
                chunk,
                chunk_index=index,
                namespace=namespace_value,
                aliases=normalized_aliases,
                lexical_text=build_lexical_text(
                    chunk.page_title,
                    chunk.section_title,
                    chunk.text,
                    normalized_aliases,
                ),
                content_hash=content_hash,
                chunk_id=chunk_id,
                source_path=source_path,
            )
        )
    return finalized
