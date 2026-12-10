"""Starter entry point for the reproducible project analysis."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Report the project data locations and file counts."""
    for folder in ("original", "cleaned"):
        data_dir = PROJECT_ROOT / "data" / folder
        files = sorted(path for path in data_dir.iterdir() if path.is_file() and path.name != ".gitkeep")
        print(f"{folder} data: {len(files)} file(s) in {data_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
