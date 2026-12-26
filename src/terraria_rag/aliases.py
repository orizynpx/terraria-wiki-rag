"""Redirect, acronym, and query-alias helpers.

The wiki has many community shorthands (``wof``, ``eol``, ``sdmg``) and
redirects (``Fiery Greatsword → Volcano``, ``Tizona → Legacy:Tizona``).  This
module keeps alias construction and query matching deterministic and pure so
the same records can feed lexical indexing and retrieval diagnostics.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")

# Short title acronyms such as "as" for "Ankh Shield" create noisy matches.
_MIN_ACRONYM_LENGTH = 3
_MAX_ACRONYM_LENGTH = 8


def normalize_text(text: str) -> str:
    """Case-fold, strip diacritics, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return _WS_RE.sub(" ", without_marks.casefold()).strip()


def alias_tokens(text: str) -> tuple[str, ...]:
    """Lowercase alphanumeric word tokens (punctuation is a separator)."""
    return tuple(_WORD_RE.findall(normalize_text(text)))


def normalized_alias(text: str) -> str:
    """Canonical matching form: lowercase word tokens joined by spaces."""
    return " ".join(alias_tokens(text))


def compact_alias(text: str) -> str:
    """Word tokens concatenated without spaces or punctuation."""
    return "".join(alias_tokens(text))


def acronym_for_title(title: str) -> str:
    """Return a conservative title acronym, or ``""`` when not worthwhile.

    Connector words are kept because the community shorthands include them:
    ``Wall of Flesh → wof`` and ``Eater of Worlds → eow``.
    """
    if ":" in title:
        return ""
    tokens = alias_tokens(title)
    if len(tokens) < 2:
        return ""
    acronym = "".join(token[0] for token in tokens)
    if not (_MIN_ACRONYM_LENGTH <= len(acronym) <= _MAX_ACRONYM_LENGTH):
        return ""
    return acronym


@dataclass(frozen=True)
class AliasRecord:
    alias: str
    normalized: str
    canonical_title: str
    kind: str
    in_scope: bool = True

    def to_dict(self) -> dict:
        return {
            "alias": self.alias,
            "normalized": self.normalized,
            "canonical_title": self.canonical_title,
            "kind": self.kind,
            "in_scope": self.in_scope,
        }


ALIAS_COLUMNS = ("alias", "normalized", "canonical_title", "kind", "in_scope")


def _add_alias(
    records: list[AliasRecord],
    seen: set[tuple[str, str]],
    *,
    alias: str,
    canonical_title: str,
    kind: str,
    in_scope: bool = True,
    include_compact: bool = True,
) -> None:
    normalized = normalized_alias(alias)
    if not normalized:
        return
    key = (normalized, canonical_title)
    if key not in seen:
        seen.add(key)
        records.append(
            AliasRecord(
                alias=alias.strip(),
                normalized=normalized,
                canonical_title=canonical_title,
                kind=kind,
                in_scope=in_scope,
            )
        )
    compact = compact_alias(alias)
    if (
        include_compact
        and compact
        and compact != normalized
        and (compact, canonical_title) not in seen
    ):
        seen.add((compact, canonical_title))
        records.append(
            AliasRecord(
                alias=compact,
                normalized=compact,
                canonical_title=canonical_title,
                kind="redirect_out_of_scope" if not in_scope else "compact",
                in_scope=in_scope,
            )
        )


def is_out_of_scope_content_target(title: str) -> bool:
    """True only for genuine out-of-scope content redirects such as ``Legacy:*``.

    Metadata-namespace targets (``Category:``, ``File:``, ``Template:``, ...)
    are wiki plumbing rather than old content and must not trigger abstention.
    """
    source = (title or "").strip()
    if ":" not in source:
        return False
    prefix = source.split(":", 1)[0].strip().casefold()
    return prefix == "legacy"


def build_alias_records(
    page_titles: Sequence[str],
    redirects: Iterable[tuple[str, str]] = (),
    *,
    extra_aliases: Mapping[str, Sequence[str]] | None = None,
) -> list[AliasRecord]:
    """Build title, acronym, redirect, and curated aliases for in-scope pages.

    ``redirects`` is an iterable of ``(source_title, target_title)`` pairs from
    the ZIM.  A redirect whose target is not in ``page_titles`` (for example
    ``Tizona → Legacy:Tizona``) is retained with ``in_scope=False`` so retrieval
    can flag an out-of-scope query for abstention.
    """
    pages = set(page_titles)
    records: list[AliasRecord] = []
    seen: set[tuple[str, str]] = set()

    for title in sorted(pages):
        _add_alias(
            records,
            seen,
            alias=title,
            canonical_title=title,
            kind="title",
        )
        acronym = acronym_for_title(title)
        if acronym:
            _add_alias(
                records,
                seen,
                alias=acronym,
                canonical_title=title,
                kind="acronym",
                include_compact=False,
            )

    for source, target in sorted(set(redirects)):
        source = (source or "").strip()
        target = (target or "").strip()
        if not source or not target or source == target:
            continue
        if target in pages:
            in_scope = True
            kind = "redirect"
        else:
            # Keep only genuine out-of-scope content redirects such as
            # Legacy:Tizona; metadata redirects are wiki plumbing.
            if not is_out_of_scope_content_target(target):
                continue
            in_scope = False
            kind = "redirect_out_of_scope"
        _add_alias(
            records,
            seen,
            alias=source,
            canonical_title=target,
            kind=kind,
            in_scope=in_scope,
        )

    for canonical, aliases in sorted((extra_aliases or {}).items()):
        if canonical not in pages:
            continue
        for alias in aliases:
            _add_alias(
                records,
                seen,
                alias=alias,
                canonical_title=canonical,
                kind="curated",
            )

    records.sort(
        key=lambda record: (
            record.canonical_title.casefold(),
            record.in_scope is False,
            record.kind,
            record.normalized,
        )
    )
    return records


def aliases_by_page(records: Sequence[AliasRecord]) -> dict[str, tuple[str, ...]]:
    """Map each in-scope canonical page to its unique lexical alias strings."""
    grouped: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if not record.in_scope:
            continue
        if record.normalized == normalized_alias(record.canonical_title):
            # The canonical title is already part of every chunk's lexical text.
            continue
        if record.normalized in seen[record.canonical_title]:
            continue
        seen[record.canonical_title].add(record.normalized)
        grouped[record.canonical_title].append(record.alias)
    return {page: tuple(aliases) for page, aliases in grouped.items()}


def build_lexical_text(
    page_title: str,
    section_title: str,
    text: str,
    aliases: Sequence[str] = (),
) -> str:
    """Assemble the BM25 field: title, section, aliases, then chunk content."""
    alias_blob = " ".join(dict.fromkeys(alias for alias in aliases if alias))
    return " ".join(
        part for part in (page_title, section_title, alias_blob, text) if part
    )


@dataclass(frozen=True)
class QueryExpansion:
    lexical_query: str
    canonical_titles: tuple[str, ...]
    out_of_scope_targets: tuple[str, ...]


_QUERY_EXPANSION_KINDS = frozenset({"acronym", "compact", "curated"})

# Short acronyms that collide with ordinary English words (for example
# ``has`` → Honey Absorbant Sponge) add noise rather than resolve a shorthand.
_COMMON_WORD_ACRONYM_KEYS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "like",
        "make",
        "may",
        "more",
        "most",
        "much",
        "must",
        "my",
        "no",
        "not",
        "of",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "said",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "two",
        "up",
        "use",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def _alias_lookup(
    records: Sequence[AliasRecord],
) -> tuple[dict[str, tuple[tuple[str, str], ...]], dict[str, tuple[str, ...]]]:
    in_scope: dict[str, list[tuple[str, str]]] = defaultdict(list)
    out_scope: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record.in_scope:
            pair = (record.canonical_title, record.kind)
            if pair not in in_scope[record.normalized]:
                in_scope[record.normalized].append(pair)
        elif is_out_of_scope_content_target(record.canonical_title):
            bucket = out_scope[record.normalized]
            if record.canonical_title not in bucket:
                bucket.append(record.canonical_title)
    return (
        {key: tuple(sorted(values)) for key, values in in_scope.items()},
        {key: tuple(sorted(values)) for key, values in out_scope.items()},
    )


def expand_query(question: str, records: Sequence[AliasRecord]) -> QueryExpansion:
    """Append canonical titles for aliases detected in the question.

    The raw question is preserved for dense embedding and the LLM; the expanded
    lexical query helps BM25 match canonical page terms when a user types only
    an acronym or redirect title.
    """
    tokens = alias_tokens(question)
    in_scope, out_scope = _alias_lookup(records)
    if not tokens or not (in_scope or out_scope):
        return QueryExpansion(question, (), ())

    max_terms = max((len(key.split()) for key in (*in_scope, *out_scope)), default=1)
    out_found: list[str] = []
    question_token_set = set(tokens)
    matches: list[tuple[int, str, str]] = []

    for start in range(len(tokens)):
        for size in range(1, min(max_terms, len(tokens) - start) + 1):
            key = " ".join(tokens[start : start + size])
            matched_in_scope = in_scope.get(key, ())
            for title, kind in matched_in_scope:
                # Single common words such as "summon" or "craft" are often
                # redirect aliases; expanding them adds unrelated pages. Keep
                # single-token expansion for real shorthands (acronyms,
                # compact forms, curated aliases), plus multi-word aliases.
                if size < 2 and kind not in _QUERY_EXPANSION_KINDS:
                    continue
                if kind == "acronym" and key in _COMMON_WORD_ACRONYM_KEYS:
                    continue
                matches.append((size, key, title))
            # Only report an out-of-scope match when no in-scope alias owns it.
            if key not in in_scope:
                for target in out_scope.get(key, ()):
                    if target not in out_found:
                        out_found.append(target)

    # A full title already present in the question owns its component words:
    # "Rod of Discord" must not also expand the word "rod" to unrelated ROD
    # acronym pages.
    long_title_tokens: set[str] = set()
    for size, _, title in matches:
        if size > 1:
            long_title_tokens.update(alias_tokens(title))

    canonical_found: list[str] = []
    for size, key, title in matches:
        if size == 1 and key in long_title_tokens:
            continue
        if title not in canonical_found:
            canonical_found.append(title)

    additions: list[str] = []
    for title in canonical_found:
        title_tokens = alias_tokens(title)
        if not (title_tokens and all(token in question_token_set for token in title_tokens)):
            additions.append(title)

    lexical_query = " ".join([question.strip(), *additions]).strip()
    return QueryExpansion(
        lexical_query=lexical_query,
        canonical_titles=tuple(canonical_found),
        out_of_scope_targets=tuple(out_found),
    )
