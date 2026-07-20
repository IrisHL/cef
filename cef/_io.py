import SimpleITK as sitk
import numpy as np
from pathlib import Path


def load_nifti(path: str | Path):
    img = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(img), img


def save_nifti(data: np.ndarray, path: str | Path, reference_img=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = sitk.GetImageFromArray(data)
    if reference_img is not None:
        out.CopyInformation(reference_img)
    sitk.WriteImage(out, str(path))
