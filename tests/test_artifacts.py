from terraria_rag.artifacts import copy_file, read_json, sha256_file, write_json


def test_write_read_json_and_copy_file(tmp_path):
    source = tmp_path / "nested" / "manifest.json"
    write_json(source, {"b": 2, "a": "é"})
    assert read_json(source) == {"a": "é", "b": 2}
    assert source.read_text(encoding="utf-8").endswith("\n")

    copied = copy_file(source, tmp_path / "out" / "manifest.json")
    assert copied.read_bytes() == source.read_bytes()
    assert sha256_file(source) == sha256_file(copied)
    assert len(sha256_file(source)) == 64
