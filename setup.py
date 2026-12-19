"""Build shim: the canonical model assets live ONCE in ./models (repo root).

Wheel builds copy them into the package (cunseg/models/) so `Segmenter()`
with no arguments works after `pip install .`, without tracking a duplicate
copy of multi-MB ONNX files in the source tree. Source-checkout users are
served by the wrapper's fallback to ../models relative to the package —
no copy needed in either case.
"""
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
MODEL_FILES = ("cun-seg.onnx", "cun-seg-max.onnx", "cun-seg-lite.onnx", "cun-seg-nano.onnx",
               "cun-seg.bin", "vocab.json", "vocab-lite.json", "vocab-nano.json",
               "config.json", "config-lite.json", "config-nano.json", "manifest.json")


class BuildPy(build_py):
    def run(self) -> None:
        super().run()
        src = ROOT / "models"
        dst = Path(self.build_lib) / "cunseg" / "models"
        dst.mkdir(parents=True, exist_ok=True)
        for name in MODEL_FILES:
            f = src / name
            if f.exists():
                self.copy_file(str(f), str(dst / name))


setup(cmdclass={"build_py": BuildPy})
