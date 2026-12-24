import pytest

from terraria_rag.index import (
    archive_database,
    attach_vectors,
    build_fts_index,
    build_metadata_filter,
    build_scalar_indexes,
    build_vector_index,
    create_chunks_table,
    lancedb_table_schema,
    open_chunks_table,
    records_to_table,
    restore_database,
    search_dense,
    search_lexical,
)


def make_record(
    row_id,
    chunk_id,
    page_title,
    namespace,
    text,
    lexical_text,
    snapshot="snap",
):
    return {
        "row_id": row_id,
        "chunk_id": chunk_id,
        "page_title": page_title,
        "namespace": namespace,
        "section_title": "Sec",
        "section_path": ["Sec"],
        "chunk_type": "prose",
        "chunk_index": 0,
        "url": f"https://example.test/{page_title}",
        "text": text,
        "token_count": 10,
        "char_count": len(text),
        "content_hash": f"hash-{chunk_id}",
        "aliases": [],
        "lexical_text": lexical_text,
        "source_path": f"A/{page_title}",
        "snapshot": snapshot,
    }


@pytest.fixture()
def records():
    return [
        make_record(
            0,
            "c1",
            "Wall of Flesh",
            "main",
            "Wall of Flesh wof summoning",
            "Wall of Flesh wof summon guide voodoo doll",
        ),
        make_record(
            1,
            "c2",
            "Zenith",
            "main",
            "Zenith swords damage 190",
            "Zenith swords damage 190",
        ),
        make_record(
            2,
            "c3",
            "Guide:Class setups",
            "guide",
            "class setups mage",
            "Guide Class setups mage",
        ),
        make_record(
            3,
            "c4",
            "S.D.M.G.",
            "main",
            "S.D.M.G. drops from Moon Lord",
            "S.D.M.G. sdmg Space Dolphin Machine Gun drops from Moon Lord",
        ),
    ]


@pytest.fixture()
def lancedb_path(tmp_path, records):
    db_path = tmp_path / "lancedb"
    table = records_to_table(records)
    data = attach_vectors(
        table,
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dim=4,
    )
    tbl = create_chunks_table(db_path, data)
    build_fts_index(tbl)
    build_scalar_indexes(tbl)
    return db_path


def test_schema_and_vector_attachment_validation(records):
    table = records_to_table(records)
    assert table.num_rows == 4
    assert "vector" not in table.column_names
    with pytest.raises(ValueError, match="vectors must have shape"):
        attach_vectors(table, [[1, 2]], dim=4)
    schema = lancedb_table_schema(dim=4)
    assert schema.names[-1] == "vector"


def test_metadata_filter_quotes_values_and_combines_conditions():
    assert build_metadata_filter(namespaces=()) is None
    assert (
        build_metadata_filter(snapshot="a'b", conditions=("token_count > 5",))
        == "namespace IN ('main', 'guide') AND snapshot = 'a''b' AND (token_count > 5)"
    )


def test_dense_search_applies_metadata_filter(lancedb_path):
    table = open_chunks_table(lancedb_path)
    where = build_metadata_filter(snapshot="snap")
    rows = search_dense(
        table,
        [0, 0, 1, 0],
        limit=2,
        where=build_metadata_filter(namespaces=("guide",), snapshot="snap"),
    )
    assert [row["chunk_id"] for row in rows] == ["c3"]
    assert search_dense(table, [1, 0, 0, 0], limit=1, where=where)[0]["chunk_id"] == "c1"


def test_lexical_search_matches_acronyms_and_aliases(lancedb_path):
    table = open_chunks_table(lancedb_path)
    where = build_metadata_filter(snapshot="snap")
    assert [r["chunk_id"] for r in search_lexical(table, "wof", limit=3, where=where)] == [
        "c1"
    ]
    assert [
        r["chunk_id"] for r in search_lexical(table, "sdmg", limit=3, where=where)
    ] == ["c4"]
    assert search_lexical(table, "S.D.M.G.", limit=3, where=where)[0]["chunk_id"] == "c4"
    assert search_lexical(table, "   ", limit=3, where=where) == []


def test_snapshot_archive_restore_roundtrip(tmp_path, lancedb_path):
    archive = archive_database(lancedb_path, tmp_path / "lancedb.tar.gz")
    assert archive.exists()
    restored = restore_database(archive, tmp_path / "restored")
    table = open_chunks_table(restored)
    rows = search_lexical(table, "sdmg", limit=3, where="namespace = 'main'")
    assert [row["chunk_id"] for row in rows] == ["c4"]

    with pytest.raises(FileExistsError):
        restore_database(archive, restored)
    restore_database(archive, restored, overwrite=True)


def test_unsupported_vector_index_type_raises(lancedb_path):
    table = open_chunks_table(lancedb_path)
    with pytest.raises(ValueError, match="unsupported vector index type"):
        build_vector_index(table, index_type="NOT_REAL")
