"""LanceDB schema, index construction, filtered search, and snapshot helpers.

LanceDB is the single serving store: vectors, BM25 full-text data, and scalar
metadata live in one Lance table.  The notebooks build a local dataset and
archive it to Drive; inference restores the same dataset on local disk.
"""

from __future__ import annotations

import shutil
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa

from .config import EMBEDDING_DIM, LANCEDB_TABLE_NAME

# ---------------------------------------------------------------------------
# Arrow schemas
# ---------------------------------------------------------------------------

_BASE_FIELDS = [
    ("row_id", pa.int64()),
    ("chunk_id", pa.string()),
    ("page_title", pa.string()),
    ("namespace", pa.string()),
    ("section_title", pa.string()),
    ("section_path", pa.list_(pa.string())),
    ("chunk_type", pa.string()),
    ("chunk_index", pa.int32()),
    ("url", pa.string()),
    ("text", pa.string()),
    ("token_count", pa.int32()),
    ("char_count", pa.int32()),
    ("content_hash", pa.string()),
    ("aliases", pa.list_(pa.string())),
    ("lexical_text", pa.string()),
    ("source_path", pa.string()),
    ("snapshot", pa.string()),
]

CHUNK_COLUMNS = tuple(name for name, _ in _BASE_FIELDS)
SELECT_COLUMNS = tuple(name for name in CHUNK_COLUMNS if name != "lexical_text")

# Fields that may be filtered in LanceDB and benefit from scalar indexes.
SCALAR_INDEX_COLUMNS: dict[str, str] = {
    "namespace": "BITMAP",
    "chunk_type": "BITMAP",
    "snapshot": "BITMAP",
    "page_title": "BTREE",
    "token_count": "BTREE",
}


def chunk_table_schema() -> pa.Schema:
    """Arrow schema for the parse-stage ``chunks.parquet`` artifact."""
    return pa.schema([pa.field(name, dtype, nullable=False) for name, dtype in _BASE_FIELDS])


def lancedb_table_schema(dim: int = EMBEDDING_DIM) -> pa.Schema:
    """Arrow schema for the serving LanceDB table (base columns + vector)."""
    return chunk_table_schema().append(pa.field("vector", pa.list_(pa.float32(), dim)))


def records_to_table(records: Sequence[Mapping]) -> pa.Table:
    """Validate and convert chunk record dicts to a Parquet-ready Arrow table."""
    return pa.Table.from_pylist(list(records), schema=chunk_table_schema())


def attach_vectors(
    table: pa.Table,
    vectors: Sequence[Sequence[float]],
    *,
    dim: int = EMBEDDING_DIM,
) -> pa.Table:
    """Attach a fixed-size float32 embedding column to a chunk table."""
    import numpy as np

    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != table.num_rows or array.shape[1] != dim:
        raise ValueError(
            f"vectors must have shape ({table.num_rows}, {dim}), got {array.shape}"
        )
    flat = pa.array(array.reshape(-1), type=pa.float32())
    fixed = pa.FixedSizeListArray.from_arrays(flat, dim)
    return table.append_column("vector", fixed)


# ---------------------------------------------------------------------------
# LanceDB construction
# ---------------------------------------------------------------------------


def connect(db_path: str | Path):
    """Open (and create if needed) a local LanceDB database directory."""
    import lancedb

    path = Path(db_path)
    path.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(path))


def create_chunks_table(
    db_path: str | Path,
    data: pa.Table,
    *,
    table_name: str = LANCEDB_TABLE_NAME,
    mode: str = "overwrite",
):
    """Create or replace the chunks table from a vector-bearing Arrow table."""
    expected = lancedb_table_schema()
    if data.schema.names != expected.names:
        raise ValueError(
            f"table columns mismatch: expected {expected.names}, got {data.schema.names}"
        )
    db = connect(db_path)
    return db.create_table(table_name, data=data, mode=mode)


def build_fts_index(table, *, field: str = "lexical_text", replace: bool = True) -> None:
    """Build the native BM25 full-text index used by the lexical branch."""
    from lancedb.index import FTS

    table.create_index(
        field,
        config=FTS(
            base_tokenizer="simple",
            lower_case=True,
            stem=True,
            remove_stop_words=True,
            ascii_folding=True,
        ),
        replace=replace,
    )


def build_scalar_indexes(table, *, replace: bool = True) -> list[str]:
    """Build scalar indexes that accelerate metadata filters."""
    from lancedb.index import Bitmap, BTree

    built: list[str] = []
    for column, index_kind in SCALAR_INDEX_COLUMNS.items():
        config = Bitmap() if index_kind == "BITMAP" else BTree()
        table.create_index(column, config=config, replace=replace)
        built.append(column)
    return built


def build_vector_index(
    table,
    *,
    index_type: str = "IVF_HNSW_SQ",
    metric: str = "cosine",
    num_partitions: int | None = None,
    num_sub_vectors: int | None = None,
) -> None:
    """Optionally build an approximate vector index after benchmarking Flat.

    Exact Flat search is the default; call this only when the measured corpus
    size/latency makes ANN necessary and filtered recall has been checked.
    """
    from lancedb.index import IvfFlat, IvfHnswSq, IvfPq

    builders = {
        "IVF_FLAT": IvfFlat,
        "IVF_HNSW_SQ": IvfHnswSq,
        "IVF_PQ": IvfPq,
    }
    if index_type not in builders:
        raise ValueError(f"unsupported vector index type: {index_type}")
    kwargs: dict = {"distance_type": metric}
    if num_partitions is not None:
        kwargs["num_partitions"] = num_partitions
    if index_type == "IVF_PQ" and num_sub_vectors is not None:
        kwargs["num_sub_vectors"] = num_sub_vectors
    table.create_index("vector", config=builders[index_type](**kwargs), replace=True)


def open_chunks_table(
    db_path: str | Path,
    *,
    table_name: str = LANCEDB_TABLE_NAME,
):
    """Open the stored chunks table for retrieval."""
    return connect(db_path).open_table(table_name)


# ---------------------------------------------------------------------------
# Metadata filters and search
# ---------------------------------------------------------------------------


def sql_quote(value: str) -> str:
    """Escape a value for a LanceDB SQL filter literal."""
    return "'" + str(value).replace("'", "''") + "'"


def build_metadata_filter(
    *,
    namespaces: Sequence[str] = ("main", "guide"),
    snapshot: str | None = None,
    conditions: Sequence[str] = (),
) -> str | None:
    """Build a deterministic SQL filter applied to both retrieval branches."""
    clauses: list[str] = []
    if namespaces:
        values = ", ".join(sql_quote(namespace) for namespace in namespaces)
        clauses.append(f"namespace IN ({values})")
    if snapshot:
        clauses.append(f"snapshot = {sql_quote(snapshot)}")
    clauses.extend(f"({condition})" for condition in conditions)
    return " AND ".join(clauses) if clauses else None


def _with_filter(query, where: str | None):
    if where:
        return query.where(where, prefilter=True)
    return query


def search_dense(
    table,
    query_vector: Sequence[float],
    *,
    limit: int,
    where: str | None = None,
    metric: str = "cosine",
    columns: Sequence[str] = SELECT_COLUMNS,
) -> list[dict]:
    """Return dense-search rows in descending similarity (``_distance``)."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    query = (
        table.search(list(query_vector), vector_column_name="vector", query_type="vector")
        .distance_type(metric)
        .select([*columns, "_distance"])
        .limit(limit)
    )
    return _with_filter(query, where).to_list()


def search_lexical(
    table,
    query: str,
    *,
    limit: int,
    where: str | None = None,
    columns: Sequence[str] = SELECT_COLUMNS,
) -> list[dict]:
    """Return BM25 rows in descending score (``_score``)."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not (query or "").strip():
        return []
    request = (
        table.search(query, query_type="fts")
        .select([*columns, "_score"])
        .limit(limit)
    )
    return _with_filter(request, where).to_list()


# ---------------------------------------------------------------------------
# Snapshot archive helpers
# ---------------------------------------------------------------------------


def archive_database(db_path: str | Path, archive_path: str | Path) -> Path:
    """Archive a local LanceDB directory to a single tar.gz file."""
    source = Path(db_path)
    if not source.is_dir():
        raise FileNotFoundError(f"LanceDB directory not found: {source}")
    archive = Path(archive_path)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for child in sorted(source.iterdir()):
            tar.add(child, arcname=child.name)
    return archive


def restore_database(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Restore a LanceDB archive into a local directory."""
    archive = Path(archive_path)
    dest = Path(dest_dir)
    if dest.exists() and any(dest.iterdir()):
        if not overwrite:
            raise FileExistsError(f"destination is not empty: {dest}")
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # Python < 3.12 without the extraction filter argument
            tar.extractall(dest)
    return dest
