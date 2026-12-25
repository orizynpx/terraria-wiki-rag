from terraria_rag.artifacts import (
    copy_file,
    read_json,
    sha256_file,
    validate_parse_manifest,
    write_json,
)


def test_write_read_json_and_copy_file(tmp_path):
    source = tmp_path / "nested" / "manifest.json"
    write_json(source, {"b": 2, "a": "é"})
    assert read_json(source) == {"a": "é", "b": 2}
    assert source.read_text(encoding="utf-8").endswith("\n")

    copied = copy_file(source, tmp_path / "out" / "manifest.json")
    assert copied.read_bytes() == source.read_bytes()
    assert sha256_file(source) == sha256_file(copied)
    assert len(sha256_file(source)) == 64


def test_validate_parse_manifest_detects_problems(tmp_path):
    chunks = tmp_path / "chunks.parquet"
    aliases = tmp_path / "aliases.parquet"
    chunks.write_bytes(b"chunks")
    aliases.write_bytes(b"aliases")
    manifest = {
        "stage": "parse",
        "schema_version": 2,
        "snapshot": "2026-10-23",
        "chunks": 2,
        "aliases": 3,
        "chunks_sha256": sha256_file(chunks),
        "aliases_sha256": sha256_file(aliases),
        "golden_missing_pages": [],
    }
    assert validate_parse_manifest(
        manifest,
        expected_snapshot="2026-10-23",
        chunks_path=chunks,
        aliases_path=aliases,
    ) == []

    bad = dict(manifest, snapshot="old", golden_missing_pages=["Bed"])
    problems = validate_parse_manifest(
        bad,
        expected_snapshot="2026-10-23",
        chunks_path=chunks,
        aliases_path=aliases,
    )
    assert any("snapshot" in problem for problem in problems)
    assert any("golden pages" in problem for problem in problems)

    chunks.write_bytes(b"changed")
    problems = validate_parse_manifest(
        manifest,
        expected_snapshot="2026-10-23",
        chunks_path=chunks,
        aliases_path=tmp_path / "missing.parquet",
    )
    assert any("checksum mismatch" in problem for problem in problems)
    assert any("missing" in problem for problem in problems)
