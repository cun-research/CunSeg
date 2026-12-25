"""The installed package: `pip install .`, then `pytest tests`. The rules have tests of their own: `cargo test` in rust/."""
import json
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from cunseg import Segmenter, WordSpan, __version__, nfc, segment, split_syllables, split_syllables_with_offsets

PUBLIC = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((PUBLIC / "tests" / "golden.json").read_text(encoding="utf-8"))
PROFILES = ("balanced", "max", "lite", "nano")


@pytest.fixture(scope="module")
def seg():
    with Segmenter(model_dir=PUBLIC / "models") as s:
        yield s


def test_golden_vectors(seg):
    with Segmenter(model_dir=PUBLIC / "models", mode="native") as rules:
        for case in GOLDEN:
            text = case["text"]
            assert split_syllables(text) == case["syllables"]
            assert seg.segment_words(text) == case["words"], text
            assert [vars(s) for s in seg.segment_offsets(text)] == case["spans"], text
            assert rules.segment_words(text) == case["words_native"], text


def test_the_neural_model_is_the_default(seg):
    info = seg.model_info()
    assert info["mode"] == "neural" and info["profile"] == "balanced" and info["bytes"] > 0 and len(info["sha256"]) == 64
    assert Segmenter(model_dir=PUBLIC / "models", mode="native").model_info()["mode"] == "native"


@pytest.mark.parametrize("profile", PROFILES)
def test_profiles(profile):
    with Segmenter(model_dir=PUBLIC / "models", profile=profile) as s:
        assert s.model_info()["profile"] == profile
        assert s.segment("Học sinh đi học bằng xe đạp.") == "Học_sinh đi học bằng xe_đạp ."


def test_offsets_are_places_in_the_nfc_text(seg):
    text = unicodedata.normalize("NFD", "Học sinh đi học, bằng xe đạp.")
    assert seg.segment_offsets(text)[0] == WordSpan("Học_sinh", 0, 8)
    for word in seg.segment_offsets(text):
        assert nfc(text)[word.start:word.end].replace(" ", "_") == word.text
    assert [nfc(text)[a:b] for _, a, b in split_syllables_with_offsets(text)] == split_syllables(text)


def test_batch_and_threads_give_the_same(seg):
    texts = [case["text"] for case in GOLDEN] * 5
    one = [seg.segment(t) for t in texts]
    assert Segmenter(model_dir=PUBLIC / "models", threads=4).segment_batch(texts) == seg.segment_batch(texts) == one
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(seg.segment, texts)) == one


def test_normalize_surface(seg):
    text = "viết về văn hóa dân tộc việt nam"
    assert seg.segment(text) == "viết về văn_hóa dân_tộc việt_nam"
    assert Segmenter(model_dir=PUBLIC / "models", normalize_surface=True).segment(text) == "viết về văn_hoá dân_tộc việt_nam"


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError):  # never another model than the one asked for
        Segmenter(model_path=tmp_path / "nope.onnx")
    for wrong in ({"mode": "x"}, {"profile": "x"}):
        with pytest.raises(ValueError):
            Segmenter(model_dir=PUBLIC / "models", **wrong)
    closed = Segmenter(model_dir=PUBLIC / "models")
    closed.close()
    with pytest.raises(ValueError):
        closed.segment("a")


def test_command_line(seg, tmp_path):
    file = tmp_path / "a.txt"
    file.write_bytes("Học sinh đi học.\r\n\r\nxe đạp mới".encode())
    def run(*args):
        return subprocess.run([sys.executable, "-m", "cunseg", *args], capture_output=True, encoding="utf-8")
    assert run(str(file)).stdout == "Học_sinh đi học .\n\nxe_đạp mới\n"
    assert run("--json", str(file)).stdout.splitlines()[2] == '["xe_đạp", "mới"]'
    assert json.loads(run("--offsets", str(file)).stdout.splitlines()[0])[0] == {"text": "Học_sinh", "start": 0, "end": 8}
    assert run("--version").stdout == f"cunseg {__version__}\n"
    assert run(str(tmp_path / "missing.txt")).returncode == 2


def test_package_finds_its_own_model():
    assert segment("Học sinh đi học") == "Học_sinh đi học"
