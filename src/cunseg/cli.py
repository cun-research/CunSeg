"""cunseg CLI (optional Python convenience; the ONNX model works without it)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .features import nfc
from .infer import Segmenter


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cunseg", description="Vietnamese word segmentation (CunSeg ONNX)")
    ap.add_argument("--model-path", default=None, help="đường dẫn cun-seg.onnx (hoặc thư mục model)")
    ap.add_argument("--model-dir", default=None, help="thư mục chứa cun-seg.onnx + vocab.json")
    ap.add_argument("--threads", type=int, default=1, help="0 = mặc định của ONNX Runtime")
    ap.add_argument("--json", action="store_true", help="JSON list các từ mỗi dòng")
    ap.add_argument("--offsets", action="store_true", help="JSON [{text,start,end}] mỗi dòng")
    ap.add_argument("--version", action="version", version=f"cunseg {__version__}")
    ap.add_argument("files", nargs="*", help="file đầu vào (mặc định stdin); '-' = stdin")
    args = ap.parse_args(argv)
    try:
        seg = Segmenter(model_path=args.model_path, model_dir=args.model_dir,
                        threads=args.threads)
    except (FileNotFoundError, OSError) as e:
        print(f"cunseg: {e}", file=sys.stderr)
        return 2
    lines: list[str] = []
    try:
        for f in args.files or ["-"]:
            src = sys.stdin.read() if f == "-" else Path(f).read_text(encoding="utf-8")
            lines.extend(src.splitlines())
    except (OSError, UnicodeDecodeError) as e:
        print(f"cunseg: {e}", file=sys.stderr)
        return 2
    out = []
    for line in lines:
        if not line.strip():
            out.append("")
            continue
        if args.offsets:
            out.append(json.dumps([vars(s) for s in seg.segment_offsets(nfc(line))],
                                  ensure_ascii=False))
        elif args.json:
            out.append(json.dumps(seg.segment_words(nfc(line)), ensure_ascii=False))
        else:
            out.append(seg.segment(nfc(line)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
