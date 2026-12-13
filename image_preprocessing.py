from PIL import Image
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


class MRIImagePreprocessor:
    """Resize to MobileViT input size and apply a deterministic signal-processing method."""

    MODES = {"raw", "clahe", "median", "bilateral"}

    def __init__(self, mode="raw", size=224):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {sorted(self.MODES)}")
        if mode != "raw" and cv2 is None:
            raise ImportError("OpenCV is required for CLAHE/median/bilateral preprocessing")
        self.mode = mode
        self.size = size

    def __call__(self, image):
        image = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        if self.mode == "raw":
            return image
        rgb = np.asarray(image)
        if self.mode == "clahe":
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
            rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        elif self.mode == "median":
            rgb = cv2.medianBlur(rgb, 3)
        elif self.mode == "bilateral":
            rgb = cv2.bilateralFilter(rgb, d=5, sigmaColor=30, sigmaSpace=30)
        return Image.fromarray(rgb)
