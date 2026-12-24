from pathlib import Path

import pytest

from terraria_rag.chunking import (
    Block,
    ChunkingConfig,
    Section,
    _merge_stub_sections,
    _split_block_segments,
    _split_into_bodies,
    assign_row_ids,
    build_url,
    is_in_scope_path,
    namespace_for_title,
    parse_page,
)

FIXTURE = Path(__file__).parent / "fixtures" / "page.html"


def word_count(text: str) -> int:
    return len(text.split())


@pytest.fixture(scope="module")
def fixture_html() -> str:
    return FIXTURE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def fixture_config() -> ChunkingConfig:
    # Disable stub merging so short fixture sections stay separate.
    return ChunkingConfig(stub_section_tokens=0)


@pytest.fixture(scope="module")
def chunks(fixture_html, fixture_config):
    return parse_page(
        fixture_html,
        "Zenith",
        count_tokens=word_count,
        url=build_url("Zenith"),
        config=fixture_config,
    )


# ---------------------------------------------------------------------------
# URLs and namespace scope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Zenith", "https://terraria.wiki.gg/wiki/Zenith"),
        ("S.D.M.G.", "https://terraria.wiki.gg/wiki/S.D.M.G."),
        ("Guide:Class_setups", "https://terraria.wiki.gg/wiki/Guide:Class_setups"),
        ("Guide:Class setups", "https://terraria.wiki.gg/wiki/Guide:Class_setups"),
        ("A/Guide:Class_setups", "https://terraria.wiki.gg/wiki/Guide:Class_setups"),
        (
            "True Night's Edge",
            "https://terraria.wiki.gg/wiki/True_Night%27s_Edge",
        ),
        (
            "A/True_Night%27s_Edge",
            "https://terraria.wiki.gg/wiki/True_Night%27s_Edge",
        ),
        ("Wiesnbräu", "https://terraria.wiki.gg/wiki/Wiesnbr%C3%A4u"),
        ("Boss/Strategies", "https://terraria.wiki.gg/wiki/Boss/Strategies"),
    ],
)
def test_build_url(raw, expected):
    assert build_url(raw) == expected


@pytest.mark.parametrize(
    ("path", "in_scope"),
    [
        ("Zenith", True),
        ("A/Zenith", True),
        ("Guide:Class_setups", True),
        ("A/Guide:Class_setups", True),
        ("Bestiary/ja", False),
        ("Accessories/row", False),
        ("Boss/Strategies", False),
        ("Legacy:Tizona", False),
        ("A/Legacy:Tizona", False),
        ("File:Zenith.png", False),
        ("Category:Weapons", False),
        ("Template:Item", False),
        ("Special:Search", False),
        ("Talk:Zenith", False),
        ("I/Zenith.png", False),
        ("M/theme.css", False),
        ("_metadata", False),
        ("", False),
    ],
)
def test_is_in_scope_path(path, in_scope):
    assert is_in_scope_path(path) is in_scope


# ---------------------------------------------------------------------------
# HTML cleanup and sectioning
# ---------------------------------------------------------------------------


def test_chunks_carry_headers_and_exact_token_counts(chunks):
    assert chunks
    for chunk in chunks:
        assert chunk.text.startswith(f"[Page: Zenith | Section: {chunk.section_title}]")
        assert chunk.token_count == word_count(chunk.text)


def test_infobox_stats_are_kept(chunks):
    text = "\n".join(c.text for c in chunks)
    assert "Damage | 190 (Melee)" in text
    assert "Use time | 30 (Average)" in text
    assert "Table: Zenith" in text


def test_icon_alt_and_title_labels_are_preserved(chunks):
    intro = "\n".join(c.text for c in chunks if c.section_title == "Introduction")
    assert "[Desktop]" in intro
    assert "[Old-gen console]" in intro
    # "Desktop version.png" and the span title should not duplicate labels.
    assert "[Desktop][Desktop]" not in intro


def test_references_navboxes_galleries_and_excluded_sections_are_removed(chunks):
    text = "\n".join(c.text for c in chunks)
    for forbidden in (
        "[1]",
        "REFNOTE",  # sits next to a footnote but should survive only once
        "Trivia garbage",
        "Introduced.",
        "Gallery garbage",
        "Navbox garbage",
        "Contents garbage",
        "[edit]",
    ):
        if forbidden == "REFNOTE":
            assert text.count("REFNOTE") == 1
        else:
            assert forbidden not in text


def test_heading_paths_are_used_as_section_titles(chunks):
    titles = {c.section_title for c in chunks}
    assert "Introduction" in titles
    assert "Crafting / Recipes" in titles
    assert "Trivia" not in titles
    assert "History" not in titles
    assert "Gallery" not in titles


def test_table_rows_and_lists_are_serialized(chunks):
    crafting = "\n".join(
        c.text for c in chunks if c.section_title == "Crafting / Recipes"
    )
    assert "Result | Ingredients | Crafting station" in crafting
    assert "Zenith | True Night's Edge, True Excalibur | Mythril Anvil" in crafting
    assert "First note • Second note" in crafting


# ---------------------------------------------------------------------------
# Stub merging, table splitting, row ids
# ---------------------------------------------------------------------------


def test_tiny_sections_merge_into_next_section():
    html = """
    <div class="mw-parser-output">
      <h2>Tiny</h2><p>tiny stub text</p>
      <h2>Big</h2><p>one two three four five six</p>
    </div>
    """
    config = ChunkingConfig(min_tokens=10, max_tokens=20, stub_section_tokens=5)
    chunks = parse_page(html, "Page", count_tokens=word_count, config=config)
    assert len(chunks) == 1
    assert chunks[0].section_title == "Big"
    assert "tiny stub text" in chunks[0].text
    assert "one two three four five six" in chunks[0].text


def test_intro_is_never_merged_as_a_stub():
    sections = [
        Section("Introduction", [Block("short intro")]),
        Section("Body", [Block("a b c d e f g h i j")]),
    ]
    config = ChunkingConfig(stub_section_tokens=5)
    merged = _merge_stub_sections(sections, word_count, config)
    assert [s.title for s in merged] == ["Introduction", "Body"]


def test_lone_stub_section_at_the_end_folds_into_previous():
    sections = [
        Section("Body", [Block("a b c d e f g h i j")]),
        Section("Stub", [Block("tiny tail")]),
    ]
    config = ChunkingConfig(stub_section_tokens=5)
    merged = _merge_stub_sections(sections, word_count, config)
    assert [s.title for s in merged] == ["Body"]
    assert merged[0].blocks[-1].text == "tiny tail"


def test_split_table_repeats_header_and_keeps_rows_intact():
    html = """
    <div class="mw-parser-output">
      <h2>Crafting</h2>
      <table class="wikitable">
        <tr><th>H1</th><th>H2</th><th>H3</th></tr>
        <tr><td>row1</td><td>a b c d e</td><td>x</td></tr>
        <tr><td>row2</td><td>a b c d e</td><td>x</td></tr>
        <tr><td>row3</td><td>a b c d e</td><td>x</td></tr>
      </table>
    </div>
    """
    config = ChunkingConfig(
        min_tokens=3, max_tokens=8, table_max_tokens=12, stub_section_tokens=0
    )
    chunks = parse_page(html, "Page", count_tokens=word_count, config=config)
    assert len(chunks) >= 3
    for row in ("row1", "row2", "row3"):
        holders = [c for c in chunks if row in c.text]
        assert len(holders) == 1
        assert "H1 | H2 | H3" in holders[0].text
        # Row line stays intact on one line.
        assert f"{row} | a b c d e | x" in holders[0].text


def test_table_without_header_is_still_serialized():
    html = """
    <div class="mw-parser-output">
      <h2>Stats</h2>
      <table>
        <tr><th>Damage</th><td>190</td></tr>
        <tr><th>Defense</th><td>4</td></tr>
      </table>
    </div>
    """
    config = ChunkingConfig(stub_section_tokens=0)
    chunks = parse_page(html, "Page", count_tokens=word_count, config=config)
    text = "\n".join(c.text for c in chunks)
    assert "Damage | 190" in text
    assert "Defense | 4" in text
    # A label/value infobox does not get its first row repeated as a header.
    assert text.count("Damage | 190") == 1


def test_split_into_bodies_merges_short_tail_when_it_fits():
    # First body crosses min and flushes; the tail is merged back only if the
    # combined size still fits max_tokens.
    blocks = [Block("a " * 60), Block("b " * 5)]
    bodies = _split_into_bodies(
        blocks, word_count, ChunkingConfig(min_tokens=50, max_tokens=60)
    )
    assert len(bodies) == 2

    blocks = [Block("a " * 55), Block("b " * 5)]
    bodies = _split_into_bodies(
        blocks, word_count, ChunkingConfig(min_tokens=50, max_tokens=70)
    )
    assert len(bodies) == 1


def test_assign_row_ids_are_contiguous_from_start(chunks):
    records = assign_row_ids(chunks, start=10, snapshot="2026-10-23")
    assert [r["row_id"] for r in records] == list(range(10, 10 + len(chunks)))
    assert list(records[0]) == [
        "row_id",
        "chunk_id",
        "page_title",
        "namespace",
        "section_title",
        "section_path",
        "chunk_type",
        "chunk_index",
        "url",
        "text",
        "token_count",
        "char_count",
        "content_hash",
        "aliases",
        "lexical_text",
        "source_path",
        "snapshot",
    ]
    assert records[0]["snapshot"] == "2026-10-23"


def test_parse_page_returns_empty_list_for_empty_html():
    assert (
        parse_page("<html><body></body></html>", "Empty", count_tokens=word_count) == []
    )


# ---------------------------------------------------------------------------
# Final chunk metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Zenith", "main"),
        ("Guide:Class setups", "guide"),
        ("Legacy:Tizona", "legacy"),
    ],
)
def test_namespace_for_title(title, expected):
    assert namespace_for_title(title) == expected


def test_chunk_metadata_is_structured_and_deterministic(fixture_html, fixture_config):
    first = parse_page(
        fixture_html,
        "Zenith",
        count_tokens=word_count,
        aliases=("Zen", "zentih"),
        source_path="A/Zenith",
        config=fixture_config,
    )
    second = parse_page(
        fixture_html,
        "Zenith",
        count_tokens=word_count,
        aliases=("Zen", "zentih"),
        source_path="A/Zenith",
        config=fixture_config,
    )
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert [c.chunk_index for c in first] == list(range(len(first)))
    assert first[0].namespace == "main"
    assert first[0].source_path == "A/Zenith"
    assert first[0].aliases == ("Zen", "zentih")
    assert "Zen zentih" in first[0].lexical_text
    for chunk in first:
        assert len(chunk.content_hash) == 64
        assert chunk.chunk_id.startswith("chunk_")
        assert chunk.chunk_type in {"prose", "table", "mixed"}
    records = assign_row_ids(first, snapshot="snap")
    assert records[0]["char_count"] == len(first[0].text)

    intro = next(c for c in first if c.section_title == "Introduction")
    assert intro.section_path == ("Introduction",)
    crafting = next(c for c in first if c.section_title == "Crafting / Recipes")
    assert crafting.section_path == ("Crafting", "Recipes")


def test_chunk_type_distinguishes_table_prose_and_mixed():
    html = """
    <div class="mw-parser-output">
      <h2>Only table</h2>
      <table class="wikitable">
        <tr><th>Stat</th><th>Value</th></tr>
        <tr><td>Damage</td><td>190</td></tr>
      </table>
      <h2>Only prose</h2>
      <p>plain paragraph text</p>
      <h2>Both</h2>
      <p>intro sentence</p>
      <table class="wikitable">
        <tr><th>Stat</th><th>Value</th></tr>
        <tr><td>Defense</td><td>5</td></tr>
      </table>
    </div>
    """
    config = ChunkingConfig(
        min_tokens=100, max_tokens=200, table_max_tokens=100, stub_section_tokens=0
    )
    chunks = parse_page(html, "Example", count_tokens=word_count, config=config)
    by_section = {chunk.section_title: chunk.chunk_type for chunk in chunks}
    assert by_section["Only table"] == "table"
    assert by_section["Only prose"] == "prose"
    assert by_section["Both"] == "mixed"


def test_oversized_single_block_is_split_before_chunking():
    big = "word " * 50
    config = ChunkingConfig(min_tokens=5, max_tokens=10, stub_section_tokens=0)
    segments = _split_block_segments([Block(big.strip(), kind="prose")], word_count, config)
    assert len(segments) > 1
    assert all(len(body.split()) <= 10 for body, _ in segments)
    assert all(kind == "prose" for _, kind in segments)
