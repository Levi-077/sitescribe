"""Visual overlays for detections and masks.

Consolidates `draw_box.py` (box overlay) and the OpenCV mask-drawing routine in
`grounded_sam.py`. Both write an annotated copy of the image for eyeballing
results; neither is on the reasoning path.
"""
from __future__ import annotations

from PIL import Image, ImageDraw

from ..types import Detection

# Consistent colours per class.
COLOR_MAP = {
    "worker": (0, 200, 0),      # green
    "helmet": (255, 165, 0),    # orange
    "machinery": (220, 30, 30), # red
}
_DEFAULT = (255, 255, 255)


def draw_boxes(image: Image.Image, detections: list[Detection], width: int = 5) -> Image.Image:
    """Return a copy of `image` with a labelled box drawn per detection (PIL)."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for det in detections:
        color = COLOR_MAP.get(det.label, _DEFAULT)
        draw.rectangle(det.box, outline=color, width=width)
        tag = f"{det.label} {det.score:.2f}"
        x, y = det.box[0], max(0, det.box[1] - 14)
        draw.rectangle([x, y, x + 8 * len(tag), y + 14], fill=(0, 0, 0))
        draw.text((x + 2, y + 2), tag, fill=(255, 255, 255))
    return out


def draw_masks(image: Image.Image, detections: list[Detection], thickness: int = 2):
    """Draw mask contours with OpenCV. Returns a BGR numpy image (cv2 convention).

    Only used when SAM masks are present. Requires opencv-python + numpy.
    """
    import cv2
    import numpy as np

    img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    for i, det in enumerate(detections, start=1):
        if det.mask is None:
            continue
        mask_u8 = det.mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        rgb = COLOR_MAP.get(det.label, _DEFAULT)
        bgr = (rgb[2], rgb[1], rgb[0])
        cv2.drawContours(img, [largest], -1, bgr, thickness)
        x, y, _, _ = cv2.boundingRect(largest)
        tag = f"{det.label}_{i}"
        cv2.rectangle(img, (x, y - 20), (x + 8 * len(tag), y), (0, 0, 0), -1)
        cv2.putText(img, tag, (x + 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img
