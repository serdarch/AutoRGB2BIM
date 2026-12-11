"""Public starter registry. Mask zero is reserved for unassigned pixels."""

import csv
import numpy as np
from PIL import Image

# Registry row IDs are portable. ADE20K indices below refer to the zero-based model logits.
from pathlib import Path

with (
    Path(__file__).with_name("schema.csv").open(encoding="utf-8", newline="") as stream
):
    REGISTRY = list(csv.DictReader(stream))
NAMES = ["unknown"] + [r["ade_name"] for r in REGISTRY]
COLORS = np.array(
    [[38, 42, 48]]
    + [[int(r[k]) for k in ("ade_r", "ade_g", "ade_b")] for r in REGISTRY],
    np.uint8,
)
ADE_NAMES = {
    0: "wall",
    3: "floor",
    10: "cabinet",
    7: "bed",
    19: "chair",
    23: "sofa",
    15: "table",
    14: "door",
    8: "window",
    62: "bookshelf",
    22: "picture",
    45: "counter",
    33: "desk",
    18: "curtain",
    50: "refrigerator",
    65: "toilet",
    47: "sink",
    37: "bathtub",
}


def decode_mask(array, encoding, tolerance=0):
    a = np.asarray(array)
    if encoding in ("registry-id", "ade20k-id"):
        if a.ndim != 2 or a.dtype.kind not in "ui":
            raise ValueError("Expected a two-dimensional integer class map")
        if encoding == "registry-id":
            if a.min() < 0 or a.max() >= len(NAMES):
                raise ValueError("Outside starter registry ID range")
            return a.astype(np.uint8)
        if a.min() < -1 or not np.isin(np.unique(a), [-1, *range(150), 255]).all():
            raise ValueError("Expected zero-based ADE20K classes")
        mapped = np.zeros(a.shape, np.uint8)
        for idx, name in ADE_NAMES.items():
            mapped[a == idx] = NAMES.index(name)
        return mapped
    if encoding != "registry-rgb" or a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError("Specify the mask encoding and palette")
    # Keep unsupported colours unknown. A bounded distance accommodates JPEG quantisation.
    from scipy.spatial import cKDTree

    # Numeric packing preserves exact RGB values and avoids slow row-wise sorting.
    if a.dtype == np.uint8:
        flat = a.reshape(-1, 3).astype(np.uint32)
        packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
        unique, inv = np.unique(packed, return_inverse=True)
        colors = np.stack(
            [unique >> 16, (unique >> 8) & 255, unique & 255], axis=1
        ).astype(np.uint8)
    else:
        colors, inv = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True)
    dist, index = cKDTree(COLORS[1:]).query(colors)
    mapped = np.where(dist <= tolerance, index + 1, 0).astype(np.uint8)
    return mapped[inv].reshape(a.shape[:2])


def lookup_ifc(code):
    if code == 0:
        return "IfcBuildingElementProxy"
    t = REGISTRY[code - 1]["ifc_type"]
    # IfcTable is the tabular data resource. A physical table is an IfcFurniture product.
    return "IfcFurniture" if t == "IfcTable" else t


def load_pixels(path):
    from pathlib import Path

    if Path(path).suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    with Image.open(path) as im:
        return np.asarray(im).copy()
