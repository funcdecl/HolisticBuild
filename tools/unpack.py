"""Extract downloaded HolisticBuild samples, preserving existing directories."""
import argparse
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="*", help="sample IDs, e.g. fig06b fig10")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "dataset")
    args = parser.parse_args()
    archives = [args.root / f"{name}.zip" for name in args.samples] or sorted(args.root.glob("fig*.zip"))
    for path in archives:
        if path.with_suffix("").exists():
            print("Keeping", path.stem)
            continue
        with ZipFile(path) as archive:
            archive.extractall(args.root)
        print("Extracted", path.stem)


if __name__ == "__main__":
    main()
