from __future__ import annotations

import importlib.util
import sys


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    for package in ("datasets", "huggingface_hub", "pyarrow", "yaml", "PIL"):
        print(f"{package}: {'available' if importlib.util.find_spec(package) else 'not installed'}")


if __name__ == "__main__":
    main()
