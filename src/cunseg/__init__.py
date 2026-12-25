"""CunSeg: Vietnamese word segmentation.

All work is done in Rust (`cunseg._core`, source in rust/); this file only gives it a Python face.
The model is found in this order: model_path / model_dir, $CUNSEG_MODEL_DIR, $CUNSEG_MODEL_PATH, the model in
this package, ./models/cunseg, ./models.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import _core
from ._core import __version__, nfc

__all__ = ["Segmenter", "WordSpan", "segment", "split_syllables", "split_syllables_with_offsets", "nfc", "__version__"]
_MODELS = Path(__file__).parent / "models"
_StrPath = str | os.PathLike[str]


@dataclass(frozen=True)
class WordSpan:
    text: str   # word, its syllables joined with "_"
    start: int  # characters of the NFC form of the text, inclusive
    end: int    # exclusive


class Segmenter:
    """One model in memory. Threads may share it.

    mode: "neural" (also "auto") uses the model of `profile`: balanced (default), max, lite or nano;
        "native" uses the rules in cun-seg.bin, the default until version 1.2.
    normalize_surface: neural words in the spelling of the rules (hoá, khoẻ instead of hóa, khỏe).
    threads: for segment_batch; 0 = all of the processor.
    """

    def __init__(self, model_path: _StrPath | None = None, model_dir: _StrPath | None = None, threads: int = 1,
                 mode: str = "auto", normalize_surface: bool = False, profile: str | None = None):
        self._model: _core.Model | None = _core.Model(model_path, model_dir, _MODELS, mode, profile, normalize_surface)
        self.threads = threads

    def _use(self) -> _core.Model:
        if self._model is None:
            raise ValueError("this Segmenter is closed")
        return self._model

    def segment(self, text: str) -> str:
        """'Học sinh đi học' -> 'Học_sinh đi học'"""
        return self._use().segment(text)

    def segment_words(self, text: str) -> list[str]:
        return self._use().segment_words(text)

    def segment_offsets(self, text: str) -> list[WordSpan]:
        return [WordSpan(*w) for w in self._use().segment_offsets(text)]

    def segment_batch(self, texts: list[str]) -> list[str]:
        return self._use().segment_batch(list(texts), self.threads)

    def model_info(self) -> dict:
        return self._use().info()

    def close(self) -> None:
        self._model = None

    def __enter__(self) -> Segmenter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


_shared: tuple[tuple, Segmenter] | None = None


def segment(text: str, model_path: _StrPath | None = None, model_dir: _StrPath | None = None) -> str:
    """Segmenter.segment with a model that is loaded once."""
    global _shared
    if _shared is None or _shared[0] != (model_path, model_dir):
        _shared = (model_path, model_dir), Segmenter(model_path, model_dir)
    return _shared[1].segment(text)


def split_syllables_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """The syllables that the model reads, marks on their own: (syllable, start, end)."""
    return _core.split_syllables(text)


def split_syllables(text: str) -> list[str]:
    return [s for s, _, _ in _core.split_syllables(text)]
