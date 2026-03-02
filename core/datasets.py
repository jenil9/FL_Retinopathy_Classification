from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


ROOT_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Label mapping: 5 DR grades -> 4 classes
# ---------------------------------------------------------------------------

def map_retinopathy_to_4_classes(grade: int) -> int:
    """
    Map original DR grades 0-4 to 4 classes.

    Strategy: merge grade 4 into grade 3 (severe).
    Resulting labels are in {0, 1, 2, 3}.
    """
    g = int(grade)
    if g < 0:
        raise ValueError(f"Retinopathy grade must be >=0, got {g}")
    if g <= 3:
        return g
    # grades >=4 mapped to class 3
    return 3


NUM_CLASSES_4 = 4


# ---------------------------------------------------------------------------
# IDRiD Disease Grading dataset (India client)
# ---------------------------------------------------------------------------

IDRID_ROOT_DEFAULT = ROOT_DIR / "datasets" / "B. Disease Grading"
IDRID_TRAIN_IMAGES_REL = Path("1. Original Images") / "a. Training Set"
IDRID_TEST_IMAGES_REL = Path("1. Original Images") / "b. Testing Set"
IDRID_TRAIN_LABELS_REL = Path("2. Groundtruths") / "a. IDRiD_Disease Grading_Training Labels.csv"
IDRID_TEST_LABELS_REL = Path("2. Groundtruths") / "b. IDRiD_Disease Grading_Testing Labels.csv"

IDRID_IMAGE_EXTS = (".jpg", ".JPG")


class IDRiDDataset(Dataset):
    """
    IDRiD Disease Grading dataset: returns (image_tensor, 4-class retinopathy label).

    Assumes a dataframe with at least:
      - 'Image name'
      - 'Retinopathy grade'
    """

    def __init__(
        self,
        image_dir: Path,
        labels_df: pd.DataFrame,
        transform: Optional[Callable] = None,
        apply_4_class_mapping: bool = True,
        image_exts: Tuple[str, ...] = IDRID_IMAGE_EXTS,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.labels_df = labels_df.copy()
        if "Retinopathy grade" not in self.labels_df.columns:
            raise KeyError("Expected column 'Retinopathy grade' in labels dataframe.")
        if "Image name" not in self.labels_df.columns:
            raise KeyError("Expected column 'Image name' in labels dataframe.")
        self.apply_4_class_mapping = apply_4_class_mapping
        self.image_exts = image_exts
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels_df)

    def _resolve_image_path(self, name: str) -> Path:
        stem = name.replace(".jpg", "").replace(".JPG", "").strip()
        for ext in self.image_exts:
            candidate = self.image_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
        # Fallback: try without extension, letting PIL handle it if file exists.
        candidate_no_ext = self.image_dir / stem
        if candidate_no_ext.exists():
            return candidate_no_ext
        raise FileNotFoundError(f"Image not found for '{name}' in {self.image_dir}")

    def __getitem__(self, idx: int):
        row = self.labels_df.iloc[idx]
        name = str(row["Image name"])
        raw_grade = int(row["Retinopathy grade"])
        label = map_retinopathy_to_4_classes(raw_grade) if self.apply_4_class_mapping else raw_grade

        img_path = self._resolve_image_path(name)
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# ---------------------------------------------------------------------------
# DATAEU dataset (Europe client)
# ---------------------------------------------------------------------------

DATAEU_ROOT_DEFAULT = ROOT_DIR / "datasets" / "DATAEU"
DATAEU_IMAGES_REL = Path("Base11")  # images typically live under DATAEU/Base11
DATAEU_ANNOTATION_XLS = DATAEU_ROOT_DEFAULT / "Base11" / "Annotation_Base11.xls"


class DataEuDataset(Dataset):
    """
    European DR dataset for federated client 2.

    Expects:
      - annotation_df: dataframe with columns
          'Image name', 'Retinopathy grade'
      - images under `images_dir`, with filenames from 'Image name'.
    """

    def __init__(
        self,
        images_dir: Path,
        annotation_df: pd.DataFrame,
        transform: Optional[Callable] = None,
        apply_4_class_mapping: bool = True,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.df = annotation_df.copy()
        if "Image name" not in self.df.columns:
            raise KeyError("Expected column 'Image name' in DATAEU annotation.")
        if "Retinopathy grade" not in self.df.columns:
            raise KeyError("Expected column 'Retinopathy grade' in DATAEU annotation.")
        self.apply_4_class_mapping = apply_4_class_mapping
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, name: str) -> Path:
        # DATAEU filenames often include extension in the annotation.
        path = self.images_dir / name
        if path.exists():
            return path
        # Try with common image extensions if original name lacks one.
        stem = Path(name).stem
        for ext in (".tif", ".tiff", ".jpg", ".jpeg", ".png"):
            candidate = self.images_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Image not found for '{name}' in {self.images_dir}")

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        name = str(row["Image name"])
        raw_grade = int(row["Retinopathy grade"])
        label = map_retinopathy_to_4_classes(raw_grade) if self.apply_4_class_mapping else raw_grade

        img_path = self._resolve_image_path(name)
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def load_dataeu_annotation(
    dataeu_root: Path | None = None,
    annotation_path: Path | None = None,
) -> pd.DataFrame:
    """
    Load DATAEU annotation as a dataframe.

    If `annotation_path` is not provided, defaults to
    ROOT_DIR/datasets/DATAEU/Base11/Annotation_Base11.xls.
    """
    root = Path(dataeu_root) if dataeu_root is not None else DATAEU_ROOT_DEFAULT
    if annotation_path is None:
        annotation_path = root / "Base11" / "Annotation_Base11.xls"
    annotation_path = Path(annotation_path)
    if not annotation_path.exists():
        raise FileNotFoundError(f"DATAEU annotation file not found: {annotation_path}")
    df = pd.read_excel(annotation_path)
    # Keep only the columns we need
    required_cols = ["Image name", "Retinopathy grade"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in DATAEU annotation: {missing}")
    df = df[required_cols].dropna(subset=["Retinopathy grade"])
    df["Retinopathy grade"] = df["Retinopathy grade"].astype(int)
    return df


def split_train_test_dataframe(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform a simple random train/test split on a dataframe.

    Used for the DATAEU client where we only have a single annotation file.
    """
    if not 0.0 < test_ratio < 1.0:
        raise ValueError(f"test_ratio must be in (0,1), got {test_ratio}")
    df_shuffled = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    n_total = len(df_shuffled)
    n_test = int(n_total * test_ratio)
    test_df = df_shuffled.iloc[:n_test].reset_index(drop=True)
    train_df = df_shuffled.iloc[n_test:].reset_index(drop=True)
    return train_df, test_df




