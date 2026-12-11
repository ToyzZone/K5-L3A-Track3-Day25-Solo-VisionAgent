"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = box
    return [round(x1 * img_w / 1000), round(y1 * img_h / 1000), round(x2 * img_w / 1000), round(y2 * img_h / 1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    # ponytail: không exif_transpose — gold box đo trên im.size thô (io_utils.image_size), ảnh đã qua prepare_images
    with Image.open(image_path) as src:
        im = src.convert("RGB")
    w, h = im.size
    width = max(3, round(min(w, h) / 200))
    font = ImageFont.load_default(size=max(12, width * 5))
    draw = ImageDraw.Draw(im)
    for box, color, label, at_top in ((gold_box, GOLD_COLOR, "GOLD", True), (pred_box, PRED_COLOR, "PRED", False)):
        if not box:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        # GOLD gắn nhãn ở cạnh trên, PRED ở cạnh dưới để hai nhãn không đè nhau khi box trùng
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        ty = (y1 - th - 4 if y1 >= th + 4 else y1) if at_top else (y2 if y2 + th + 4 <= h else y2 - th - 4)
        draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
        draw.text((x1 + 3, ty + 2), label, fill=(255, 255, 255), font=font)
    if caption:
        tw, th = draw.textbbox((0, 0), caption, font=font)[2:]
        draw.rectangle([0, 0, tw + 10, th + 10], fill=(0, 0, 0))
        draw.text((5, 5), caption, fill=(255, 255, 255), font=font)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, "PNG")
    return out_path
