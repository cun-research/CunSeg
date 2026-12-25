"""The command `cunseg` (rust/src/cli.rs)."""
import sys

from . import _MODELS, _core


def main() -> int:
    return _core.main(sys.argv[1:], _MODELS)


if __name__ == "__main__":
    raise SystemExit(main())
