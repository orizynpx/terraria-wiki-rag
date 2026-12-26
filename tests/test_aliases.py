from terraria_rag.aliases import (
    AliasRecord,
    acronym_for_title,
    alias_tokens,
    aliases_by_page,
    build_alias_records,
    build_lexical_text,
    compact_alias,
    expand_query,
    normalized_alias,
)


def test_text_normalization_handles_case_punctuation_and_diacritics():
    assert alias_tokens("S.D.M.G.") == ("s", "d", "m", "g")
    assert normalized_alias("  True   Night's Edge ") == "true night s edge"
    assert compact_alias("S.D.M.G.") == "sdmg"
    assert compact_alias("Wiesnbräu") == "wiesnbrau"


def test_acronym_for_title_keeps_connectors_and_skips_noisy_titles():
    assert acronym_for_title("Wall of Flesh") == "wof"
    assert acronym_for_title("Eater of Worlds") == "eow"
    assert acronym_for_title("Empress of Light") == "eol"
    assert acronym_for_title("S.D.M.G.") == "sdmg"
    assert acronym_for_title("Zenith") == ""
    assert acronym_for_title("King Slime") == ""  # 2-letter acronyms are too noisy
    assert acronym_for_title("Guide:Class setups") == ""


def test_build_alias_records_handles_in_scope_and_legacy_redirects():
    pages = ["Wall of Flesh", "S.D.M.G.", "Eater of Worlds", "Volcano"]
    redirects = [
        ("Fiery Greatsword", "Volcano"),
        ("Tizona", "Legacy:Tizona"),
        ("Wof", "Wall of Flesh"),
        ("Armor set", "Category:Set items"),
        ("Bad template", "Template:Navbox"),
    ]
    records = build_alias_records(
        pages,
        redirects,
        extra_aliases={"S.D.M.G.": ["Space Dolphin Machine Gun"]},
    )

    by_key = {(r.normalized, r.canonical_title): r for r in records}
    assert by_key[("wof", "Wall of Flesh")].in_scope
    assert by_key[("sdmg", "S.D.M.G.")].in_scope
    assert by_key[("eow", "Eater of Worlds")].in_scope
    assert by_key[("fiery greatsword", "Volcano")].in_scope
    assert by_key[("fiery greatsword", "Volcano")].kind == "redirect"

    tizona = by_key[("tizona", "Legacy:Tizona")]
    assert tizona.in_scope is False
    assert tizona.kind == "redirect_out_of_scope"

    grouped = aliases_by_page(records)
    assert "wof" in grouped["Wall of Flesh"]
    assert "sdmg" in grouped["S.D.M.G."]
    assert "Space Dolphin Machine Gun" in grouped["S.D.M.G."]
    assert "Tizona" not in grouped
    # Metadata-namespace redirects must not look like out-of-scope content.
    assert not any(r.canonical_title == "Category:Set items" for r in records)
    assert not any(r.canonical_title == "Template:Navbox" for r in records)


def test_expand_query_ignores_metadata_category_redirects():
    records = build_alias_records(
        ["Health"],
        [("Armor set", "Category:Set items")],
    )
    expansion = expand_query("What is the best armor set in Terraria 2?", records)
    assert expansion.out_of_scope_targets == ()


def test_expand_query_ignores_stale_metadata_out_of_scope_records():
    records = [
        AliasRecord(
            alias="Armor set",
            normalized="armor set",
            canonical_title="Category:Set items",
            kind="redirect_out_of_scope",
            in_scope=False,
        ),
        AliasRecord(
            alias="Tizona",
            normalized="tizona",
            canonical_title="Legacy:Tizona",
            kind="redirect_out_of_scope",
            in_scope=False,
        ),
    ]
    q25 = expand_query("What is the best armor set in Terraria 2?", records)
    assert q25.out_of_scope_targets == ()
    tizona = expand_query("How do you craft the Tizona?", records)
    assert tizona.out_of_scope_targets == ("Legacy:Tizona",)


def test_expand_query_resolves_acronyms_and_flags_out_of_scope():
    records = build_alias_records(
        ["Wall of Flesh", "S.D.M.G.", "Eater of Worlds"],
        [("Tizona", "Legacy:Tizona")],
    )

    wof = expand_query("How do I summon wof?", records)
    assert "Wall of Flesh" in wof.canonical_titles
    assert "Wall of Flesh" in wof.lexical_query
    assert wof.out_of_scope_targets == ()

    sdmg = expand_query("What is the sdmg and where does it drop?", records)
    assert "S.D.M.G." in sdmg.canonical_titles

    dotted = expand_query("Explain S.D.M.G. drops", records)
    assert "S.D.M.G." in dotted.canonical_titles

    tizona = expand_query("How do you craft the Tizona?", records)
    assert tizona.out_of_scope_targets == ("Legacy:Tizona",)
    assert tizona.canonical_titles == ()


def test_expand_query_preserves_question_without_known_alias():
    records = build_alias_records(["Zenith"])
    expansion = expand_query("What is the Zenith damage?", records)
    # The title is already in the question and single-word title aliases are
    # not used for query expansion.
    assert expansion.lexical_query == "What is the Zenith damage?"
    assert expansion.canonical_titles == ()


def test_expand_query_ignores_generic_single_word_redirects():
    records = build_alias_records(
        ["Wall of Flesh", "Summon weapons"],
        [("Summon", "Summon weapons")],
    )
    expansion = expand_query("How do I summon wof?", records)
    assert "Wall of Flesh" in expansion.canonical_titles
    assert "Summon weapons" not in expansion.canonical_titles
    assert "Summon weapons" not in expansion.lexical_query


def test_expand_query_suppresses_common_word_and_redundant_acronyms():
    records = build_alias_records(
        [
            "Honey Absorbant Sponge",
            "Terra Blade",
            "Influx Waver",
            "Reflective Obsidian Dye",
            "Remnants of Devotion",
            "Rod of Discord",
        ]
    )

    comparison = expand_query(
        "Which has higher base damage, the Terra Blade or the Influx Waver, "
        "and by how much?",
        records,
    )
    assert comparison.canonical_titles == ("Terra Blade", "Influx Waver")
    assert "Honey Absorbant Sponge" not in comparison.lexical_query

    rod = expand_query(
        "What is the drop rate of the Rod of Discord from Chaos Elementals?",
        records,
    )
    assert rod.canonical_titles == ("Rod of Discord",)
    assert "Reflective Obsidian Dye" not in rod.lexical_query
    assert "Remnants of Devotion" not in rod.lexical_query


def test_build_lexical_text_includes_title_section_aliases_and_body():
    text = build_lexical_text(
        "S.D.M.G.",
        "Stats",
        "[Page: S.D.M.G. | Section: Stats] Damage | 50",
        aliases=("sdmg", "Space Dolphin Machine Gun"),
    )
    assert text.startswith("S.D.M.G. Stats sdmg Space Dolphin Machine Gun")
    assert "Damage | 50" in text
