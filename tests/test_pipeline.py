import pytest

from terraria_rag.aliases import build_alias_records, expand_query
from terraria_rag.config import RetrievalConfig
from terraria_rag.index import (
    attach_vectors,
    build_fts_index,
    build_metadata_filter,
    create_chunks_table,
    open_chunks_table,
    records_to_table,
)
from terraria_rag.pipeline import (
    required_named_pages,
    retrieve,
    scope_note_for_expansion,
    trace_to_debug_dict,
)
from terraria_rag.retrieval import rerank_candidates


def make_record(chunk_id, page, text, lexical, namespace="main"):
    return {
        "row_id": int(chunk_id[1:]),
        "chunk_id": chunk_id,
        "page_title": page,
        "namespace": namespace,
        "section_title": "Sec",
        "section_path": ["Sec"],
        "chunk_type": "prose",
        "chunk_index": 0,
        "url": f"https://terraria.wiki.gg/wiki/{page}",
        "text": text,
        "token_count": 20,
        "char_count": len(text),
        "content_hash": chunk_id,
        "aliases": [],
        "lexical_text": lexical,
        "source_path": f"A/{page}",
        "snapshot": "snap",
    }


class FakeEmbedder:
    def __init__(self):
        self.queries = []

    def encode_query(self, query):
        self.queries.append(query)
        return [1.0, 0.0, 0.0]


class FakeReranker:
    def rerank(self, query, candidates):
        # Prefer the Wall of Flesh page for this fixture.
        scores = [2.0 if c.page_title == "Wall of Flesh" else 1.0 for c in candidates]
        return rerank_candidates(candidates, scores)


@pytest.fixture()
def table(tmp_path):
    records = [
        make_record(
            "c1",
            "Wall of Flesh",
            "[Page: Wall of Flesh | Sec] throw guide voodoo doll",
            "Wall of Flesh wof summon guide voodoo doll",
        ),
        make_record(
            "c2",
            "Zenith",
            "[Page: Zenith | Sec] 190 damage",
            "Zenith 190 damage",
        ),
    ]
    data = attach_vectors(
        records_to_table(records),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dim=3,
    )
    db_path = tmp_path / "db"
    tbl = create_chunks_table(db_path, data)
    build_fts_index(tbl)
    return open_chunks_table(db_path)


def test_retrieve_runs_all_stages_and_returns_contexts(table):
    alias_records = build_alias_records(["Wall of Flesh", "Zenith"])
    config = RetrievalConfig(
        dense_top_k=5,
        lexical_top_k=5,
        rerank_candidates=5,
        max_chunks_per_page=1,
        max_context_chunks=1,
        max_context_tokens=1000,
    )
    embedder = FakeEmbedder()
    trace = retrieve(
        table,
        "How do I summon wof?",
        embedder=embedder,
        reranker=FakeReranker(),
        alias_records=alias_records,
        config=config,
        where=build_metadata_filter(snapshot="snap"),
    )
    assert "Wall of Flesh" in embedder.queries[0]
    assert trace.dense_records[0]["chunk_id"] == "c1"
    assert trace.lexical_records
    assert trace.fused
    assert trace.pool
    assert trace.reranked[0].chunk_id == "c1"
    assert trace.reranked[0].source == "rerank"
    assert [c.chunk_id for c in trace.selected] == ["c1"]
    assert trace.contexts[0].startswith("[Source 1] Wall of Flesh — Sec")

    debug = trace_to_debug_dict(trace)
    assert debug["canonical_titles"] == ["Wall of Flesh"]
    assert debug["selected"][0]["chunk_id"] == "c1"
    assert "contexts" in debug


def test_required_named_pages_only_triggers_for_multi_page_stat_comparisons():
    assert required_named_pages(
        "Which has higher base damage, the Terra Blade or the Influx Waver, "
        "and by how much?",
        ["Terra Blade", "Influx Waver"],
    ) == ("Terra Blade", "Influx Waver")
    assert required_named_pages(
        "How much more defense does the Paladin's Shield provide than the Ankh Shield?",
        ["Paladin's Shield", "Ankh Shield"],
    ) == ("Paladin's Shield", "Ankh Shield")
    assert required_named_pages(
        "How do I summon wof?",
        ["Wall of Flesh", "Wand of Frosting"],
    ) == ()
    assert required_named_pages(
        "Which has higher base damage, the Terra Blade or the Influx Waver?",
        ["Terra Blade"],
    ) == ()


def test_scope_note_for_out_of_scope_redirect():
    records = build_alias_records(["Zenith"], [("Tizona", "Legacy:Tizona")])
    expansion = expand_query("How do you craft the Tizona?", records)
    note = scope_note_for_expansion(expansion)
    assert note is not None
    assert "Legacy:Tizona" in note
    assert "out-of-scope" in note
    assert scope_note_for_expansion(expand_query("What is Zenith?", records)) is None
