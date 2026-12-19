"""CunSeg — portable Vietnamese word segmentation (ONNX model-first).

The ONNX model in models/ (cun-seg.onnx + vocab.json) is the product; this
package is an optional Python convenience wrapper. See README.md.
"""
from .features import nfc, split_syllables, split_syllables_with_offsets
from .infer import Segmenter, WordSpan, decode_words

__version__ = "1.0.0"
__all__ = ["Segmenter", "WordSpan", "segment", "split_syllables",
           "split_syllables_with_offsets", "decode_words", "nfc", "__version__"]

_segmenter: Segmenter | None = None
_segmenter_key: tuple = (None, None)

def segment(text: str, model_path=None, model_dir=None) -> str:
    """Segment with a lazily-created shared Segmenter (re-created if the model path changes)."""
    global _segmenter, _segmenter_key
    if _segmenter is None or (model_path, model_dir) != _segmenter_key:
        _segmenter = Segmenter(model_path=model_path, model_dir=model_dir)
        _segmenter_key = (model_path, model_dir)
    return _segmenter.segment(text)
