#!/usr/bin/env python3
"""
Inspect dataset structure: folder tree, annotation files, image counts,
label detection, and validation. Output saved to dataset_report.txt.
"""

import argparse
import os
import re
import sys
from io import StringIO

import pandas as pd


# Image extensions to count
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Annotation file extensions
ANNOTATION_EXTENSIONS = {".csv", ".xls", ".xlsx"}

# Common names that suggest a label/class column
LABEL_COLUMN_PATTERNS = [
    r"label",
    r"class",
    r"category",
    r"category_id",
    r"class_id",
    r"type",
    r"annotation",
    r"tag",
    r"name",
]
LABEL_REGEX = re.compile("|".join(LABEL_COLUMN_PATTERNS), re.IGNORECASE)

# Common names that suggest an image/filename column
IMAGE_COLUMN_PATTERNS = [
    r"image",
    r"filename",
    r"file_name",
    r"file",
    r"path",
    r"img",
    r"id",
    r"image_id",
]
IMAGE_COLUMN_REGEX = re.compile("|".join(IMAGE_COLUMN_PATTERNS), re.IGNORECASE)


def get_depth(root: str, path: str) -> int:
    """Return depth of path relative to root (root = 0)."""
    rel = os.path.relpath(path, root)
    if rel == ".":
        return 0
    return len(rel.split(os.sep))


def folder_tree(root: str, max_depth: int = 3) -> list[str]:
    """Build folder tree up to max_depth using os.walk."""
    lines = []
    root = os.path.abspath(root)
    lines.append(root + os.sep)
    seen_dirs = {root}
    for dirpath, dirnames, _ in os.walk(root, topdown=True):
        depth = get_depth(root, dirpath)
        if depth >= max_depth:
            dirnames.clear()
            continue
        prefix = "  " * (depth + 1)
        for d in sorted(dirnames):
            full = os.path.join(dirpath, d)
            if full not in seen_dirs:
                seen_dirs.add(full)
                lines.append(prefix + d + os.sep)
    return lines


def find_annotation_files(root: str) -> list[tuple[str, str]]:
    """Return list of (full_path, rel_path) for CSV/XLS/XLSX under root."""
    root = os.path.abspath(root)
    out = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            ext = os.path.splitext(f)[1].lower()
            if ext in ANNOTATION_EXTENSIONS:
                full = os.path.join(dirpath, f)
                rel = os.path.relpath(full, root)
                out.append((full, rel))
    return sorted(out, key=lambda x: x[1])


def read_annotation_df(path: str) -> pd.DataFrame | None:
    """Read CSV or Excel file into a DataFrame. Returns None on error."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".csv":
            return pd.read_csv(path)
        if ext == ".xlsx":
            return pd.read_excel(path, engine="openpyxl")
        if ext == ".xls":
            return pd.read_excel(path, engine="xlrd")
    except Exception:
        pass
    return None


def detect_label_columns(df: pd.DataFrame) -> list[str]:
    """Detect columns that look like class/label columns by name."""
    candidates = []
    for col in df.columns:
        if LABEL_REGEX.search(str(col)):
            candidates.append(col)
    if not candidates:
        for col in df.columns:
            if df[col].dtype in ("object", "category") or (
                pd.api.types.is_integer_dtype(df[col]) and df[col].nunique() < 100
            ):
                candidates.append(col)
    return candidates[:5]  # limit to first 5 candidates


def detect_image_column(df: pd.DataFrame) -> str | None:
    """Return first column name that looks like image/filename column."""
    for col in df.columns:
        if IMAGE_COLUMN_REGEX.search(str(col)):
            return col
    if len(df.columns) >= 1:
        return df.columns[0]
    return None


def image_counts_per_folder(root: str) -> list[tuple[str, int]]:
    """Return (folder_rel_path, count) for each folder that has images."""
    root = os.path.abspath(root)
    folder_counts = {}
    for dirpath, _, filenames in os.walk(root):
        count = sum(
            1
            for f in filenames
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        )
        if count > 0:
            rel = os.path.relpath(dirpath, root)
            folder_counts[rel] = count
    return sorted(folder_counts.items(), key=lambda x: x[0])


def all_image_filenames_by_folder(root: str) -> dict[str, set[str]]:
    """Return map: rel_folder -> set of image basenames (no path)."""
    root = os.path.abspath(root)
    by_folder = {}
    for dirpath, _, filenames in os.walk(root):
        images = {
            f
            for f in filenames
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        }
        if images:
            rel = os.path.relpath(dirpath, root)
            by_folder[rel] = images
    return by_folder


def example_image_patterns(by_folder: dict[str, set[str]], per_folder: int = 5) -> dict[str, list[str]]:
    """Return example filenames per folder (first N)."""
    out = {}
    for folder, names in sorted(by_folder.items()):
        out[folder] = sorted(names)[:per_folder]
    return out


def check_image_names_match_annotations(
    root: str,
    annotation_paths: list[tuple[str, str]],
    images_by_folder: dict[str, set[str]],
) -> list[str]:
    """Check if annotation image references exist as files. Return report lines."""
    root_abs = os.path.abspath(root)
    lines = []
    for full_path, rel_path in annotation_paths:
        df = read_annotation_df(full_path)
        if df is None or df.empty:
            lines.append(f"  [{rel_path}] Could not read or empty.")
            continue
        img_col = detect_image_column(df)
        if not img_col:
            lines.append(f"  [{rel_path}] No image column detected.")
            continue
        values = df[img_col].dropna().astype(str).str.strip()
        refs = {os.path.basename(v) for v in values}

        all_images = set()
        for imgs in images_by_folder.values():
            all_images.update(imgs)
        stems = {os.path.splitext(im)[0]: im for im in all_images}

        def ref_matches(ref: str) -> bool:
            if ref in all_images:
                return True
            stem = os.path.splitext(ref)[0]
            return stem in stems

        matched = sum(1 for r in refs if ref_matches(r))
        total = len(refs)
        pct = (100.0 * matched / total) if total else 0
        lines.append(f"  [{rel_path}] Image column: '{img_col}' | References: {total} | Matched: {matched} ({pct:.1f}%)")
    return lines


def run_inspection(root: str) -> str:
    """Run full inspection and return report text."""
    out = StringIO()
    root_abs = os.path.abspath(root)
    if not os.path.isdir(root_abs):
        return f"Error: not a directory: {root_abs}\n"

    def w(*args, **kwargs):
        print(*args, **kwargs, file=out)

    w("=" * 60)
    w("DATASET STRUCTURE REPORT")
    w("Root:", root_abs)
    w("=" * 60)

    # 1. Folder tree (depth 3)
    w("\n--- 1. FOLDER TREE (depth 3) ---\n")
    for line in folder_tree(root_abs, max_depth=3):
        w(line)

    # 2. Annotation files
    ann_files = find_annotation_files(root_abs)
    w("\n--- 2. ANNOTATION FILES (CSV / XLS / XLSX) ---\n")
    if not ann_files:
        w("None found.")
    else:
        for full, rel in ann_files:
            w(" ", rel)

    # 3–5, 8–9: per-file columns, first 5 rows, label columns, unique values
    w("\n--- 3–5, 8–9. COLUMNS, FIRST 5 ROWS, LABEL COLUMNS, UNIQUE LABELS ---\n")
    for full, rel in ann_files:
        w(f"\n>>> {rel}")
        df = read_annotation_df(full)
        if df is None:
            w("  (Could not read file.)")
            continue
        w("  Columns:", list(df.columns))
        w("  First 5 rows:")
        w(df.head().to_string())
        label_cols = detect_label_columns(df)
        w("  Detected label/class columns:", label_cols if label_cols else "(none)")
        for col in label_cols:
            uniq = df[col].dropna().unique()
            w(f"    Unique values in '{col}':", sorted(str(x) for x in uniq)[:50])
            if len(uniq) > 50:
                w(f"    ... and {len(uniq) - 50} more")

    # 5. Image count per folder
    w("\n--- 5. IMAGE FILE COUNT PER FOLDER (.jpg, .png, .jpeg) ---\n")
    counts = image_counts_per_folder(root_abs)
    if not counts:
        w("No image folders found.")
    else:
        for folder, count in counts:
            w(f"  {folder or '.'}: {count}")

    # 6. Example image filename patterns
    images_by_folder = all_image_filenames_by_folder(root_abs)
    examples = example_image_patterns(images_by_folder, per_folder=5)
    w("\n--- 6. EXAMPLE IMAGE FILENAME PATTERNS ---\n")
    for folder, names in sorted(examples.items()):
        w(f"  {folder or '.'}:")
        for n in names:
            w(f"    {n}")

    # 7. Image names vs annotation entries
    w("\n--- 7. IMAGE NAMES VS ANNOTATION ENTRIES ---\n")
    for line in check_image_names_match_annotations(root_abs, ann_files, images_by_folder):
        w(line)

    # 10 is saving to file (handled in main)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(
        description="Inspect dataset structure and write report to dataset_report.txt"
    )
    parser.add_argument(
        "--path",
        required=True,
        metavar="DATASET_FOLDER",
        help="Root path of the dataset folder to scan",
    )
    parser.add_argument(
        "--output",
        default="dataset_report.txt",
        help="Output report file (default: dataset_report.txt)",
    )
    args = parser.parse_args()
    report = run_inspection(args.path)
    print(report, end="")
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved to: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
