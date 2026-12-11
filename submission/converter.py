"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order).
# Đã xác nhận bằng convention_probe.json: norm1000/xyxy mean IoU 0.578, cao nhất trong 6 giả thuyết.
INFERRED_SCALE = "norm1000"  # "norm1000" | "relative01" | "absolute_pixels"
INFERRED_ORDER = "xyxy"      # "xyxy" | "yxyx"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    v = [float(x) for x in raw_box]
    if len(v) != 4:
        raise ValueError(f"raw_box cần 4 số: {raw_box!r}")
    if INFERRED_ORDER == "yxyx":
        v = [v[1], v[0], v[3], v[2]]
    fx, fy = {"norm1000": (1.0, 1.0), "relative01": (1000.0, 1000.0),
              "absolute_pixels": (1000.0 / img_w, 1000.0 / img_h)}[INFERRED_SCALE]
    x1, x2 = sorted((v[0] * fx, v[2] * fx))
    y1, y2 = sorted((v[1] * fy, v[3] * fy))
    return [round(min(1000.0, max(0.0, t)), 1) for t in (x1, y1, x2, y2)]
