import sys

from .cli import main


if __name__ == "__main__":
    sys.argv[0] = "gpu-burn"
    raise SystemExit(main())
