"""
Extract the four MVFouls split zips and summarize the resulting structure.

Run after ``scripts/download_mvfouls.py``. Idempotent: splits that are
already extracted are skipped.

Usage:
    python scripts/extract_mvfouls.py
"""

import json
import os
import sys
import zipfile
from pathlib import Path

from dotenv import load_dotenv


SPLITS = ["train", "valid", "test", "challenge"]


def extract_split(zip_path: Path, target_dir: Path) -> bool:
    """Extract a split zip. Return True if extraction ran, False if skipped."""
    marker = target_dir / ".extracted"
    if marker.exists():
        print(f"  [skip] {zip_path.name} already extracted.")
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [extract] {zip_path.name} -> {target_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    marker.touch()
    return True


def summarize_tree(root: Path, max_depth: int = 3, max_entries_per_dir: int = 8) -> None:
    """Print a compact tree view so we can see how data is laid out."""
    print(f"\n[tree] {root}")
    root_depth = len(root.parts)

    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).parts) - root_depth
        if depth > max_depth:
            dirnames[:] = []
            continue

        indent = "  " * depth
        print(f"{indent}{Path(dirpath).name}/  ({len(dirnames)} dirs, {len(filenames)} files)")

        # Preview a few filenames so we see extensions and naming.
        for name in sorted(filenames)[:max_entries_per_dir]:
            print(f"{indent}  {name}")
        if len(filenames) > max_entries_per_dir:
            print(f"{indent}  ... (+{len(filenames) - max_entries_per_dir} more)")

        # Deterministic ordering for dirs.
        dirnames.sort()


def show_first_annotation(root: Path) -> None:
    """Find the first JSON annotation file and print head / schema hints."""
    candidates = list(root.rglob("*.json"))
    if not candidates:
        print("\n[annotations] No JSON files found under", root)
        return

    sample = sorted(candidates)[0]
    print(f"\n[annotations] Sample JSON: {sample}")
    try:
        data = json.loads(sample.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"  Could not parse as JSON: {exc}")
        return

    print(f"  Top-level type: {type(data).__name__}")
    if isinstance(data, dict):
        print(f"  Top-level keys: {list(data.keys())[:20]}")
        # Peek into the first nested value if it looks like a record dict.
        for k, v in list(data.items())[:2]:
            print(f"  {k!r} -> type={type(v).__name__}, "
                  f"preview={json.dumps(v, ensure_ascii=False)[:300]}")
    elif isinstance(data, list):
        print(f"  Length: {len(data)}")
        if data:
            print(f"  First item preview: {json.dumps(data[0], ensure_ascii=False)[:500]}")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    env_path = repo_root / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    data_dir = Path(os.environ.get("SOCCERNET_DATA_DIR", "./data/SoccerNet")).resolve()
    mvfouls_root = data_dir / "mvfouls"
    if not mvfouls_root.exists():
        print(f"ERROR: {mvfouls_root} does not exist. Run download_mvfouls.py first.",
              file=sys.stderr)
        return 1

    print(f"[extract] mvfouls root: {mvfouls_root}")
    extracted_any = False
    for split in SPLITS:
        zip_path = mvfouls_root / f"{split}.zip"
        split_dir = mvfouls_root / split
        if not zip_path.exists():
            print(f"  [warn] {zip_path} missing.")
            continue
        if extract_split(zip_path, split_dir):
            extracted_any = True

    if not extracted_any:
        print("[extract] All splits already extracted.")

    summarize_tree(mvfouls_root, max_depth=3)
    show_first_annotation(mvfouls_root)

    return 0


if __name__ == "__main__":
    sys.exit(main())
