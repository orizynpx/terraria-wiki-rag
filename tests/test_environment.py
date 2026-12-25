from terraria_rag import environment
from terraria_rag.environment import (
    LLAMA_CPP_VERSION,
    detect_runtime,
    find_kaggle_artifact_source,
    find_kaggle_zim,
    llama_cpp_install_command,
    select_llama_cpp_wheel_tag,
)


def test_detect_runtime_prefers_kaggle_when_colab_markers_exist(monkeypatch):
    existing = {"/kaggle", "/content"}

    class FakePath:
        def __init__(self, value):
            self.value = str(value)

        def exists(self):
            return self.value in existing

    monkeypatch.setattr(environment, "Path", FakePath)
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: object())
    assert detect_runtime() == "kaggle"


def test_detect_runtime_falls_back_to_colab_and_local(monkeypatch):
    class FakePath:
        def __init__(self, value):
            self.value = str(value)

        def exists(self):
            return self.value == "/content"

    monkeypatch.setattr(environment, "Path", FakePath)
    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: object())
    assert detect_runtime() == "colab"

    monkeypatch.setattr(environment.importlib.util, "find_spec", lambda name: None)
    assert detect_runtime() == "local"


def test_find_kaggle_zim_searches_nested_inputs(tmp_path):
    nested = tmp_path / "dataset" / "zim"
    nested.mkdir(parents=True)
    zim = nested / "terraria.wiki.gg_en_all_full_2026-10.zim"
    zim.write_bytes(b"zim")
    assert find_kaggle_zim(tmp_path) == zim
    assert find_kaggle_zim(tmp_path / "missing") is None


def test_find_kaggle_artifact_source_requires_complete_parse_set(tmp_path):
    incomplete = tmp_path / "dataset-a" / "processed"
    incomplete.mkdir(parents=True)
    (incomplete / "parse_manifest.json").write_text("{}", encoding="utf-8")
    complete = tmp_path / "dataset-b" / "processed"
    complete.mkdir(parents=True)
    (complete / "parse_manifest.json").write_text("{}", encoding="utf-8")
    (complete / "chunks.parquet").write_bytes(b"x")
    (complete / "aliases.parquet").write_bytes(b"y")
    assert find_kaggle_artifact_source(tmp_path) == complete
    assert find_kaggle_artifact_source(tmp_path / "missing") is None


def test_select_llama_cpp_wheel_tag_by_cuda_version():
    assert select_llama_cpp_wheel_tag("13.0") == "cu130"
    assert select_llama_cpp_wheel_tag("12.4") == "cu124"
    assert select_llama_cpp_wheel_tag("12.5") == "cu125"
    assert select_llama_cpp_wheel_tag("12.8") == "cu125"
    assert select_llama_cpp_wheel_tag(None) == "cu124"


def test_llama_cpp_install_command_uses_matching_wheel_index():
    command = llama_cpp_install_command("/usr/bin/python", "13.0")
    assert command[:4] == ["/usr/bin/python", "-m", "pip", "install"]
    assert "--force-reinstall" in command
    assert "--no-deps" in command
    assert f"llama-cpp-python=={LLAMA_CPP_VERSION}" in command
    assert (
        "https://abetlen.github.io/llama-cpp-python/whl/cu130" in command
    )
