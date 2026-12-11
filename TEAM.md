# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Solo
- **Level/lớp:** K5-L3A — Track 3 — Day 25
- **Link repo nhóm:** https://github.com/ToyzZone/K5-L3A-Track3-Day25-Solo-VisionAgent

> Làm solo: 1 thành viên đảm nhận cả 4 vai trò. `python src/run_lab.py check` vì thế luôn báo lỗi "members phải là danh sách 3–4 thành viên"; các bước probe / sweep / main / stress / overlays / report được chạy riêng từng lệnh.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyen Minh Thong | 2A202603637 | Infra & Sweep Lead + Data & Probe Lead + Core Pipeline Lead + Stress Test & QA Lead | Host Qwen3-VL-4B trên Colab T4 + ngrok, chạy sweep; tạo 13 ảnh BYOD + gold.jsonl, viết `geometry.py`, `probe.py`, `converter.py`; viết `enforce_consistency`, `overlay.py`, `sweep.find_sweet_spot`, chạy main/overlay; viết `DEFENDED_SYSTEM_PROMPT`, chạy stress và viết report |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## NguyenMinhThong-2A202603637

- Vai trò: cả 4 vai trò (Infra & Sweep, Data & Probe, Core Pipeline, Stress Test & QA).
- Phần đã làm (file / commit): `src/lab25/geometry.py`, `src/lab25/probe.py`, `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/sweep.py` (`find_sweet_spot`), `src/lab25/overlay.py`, `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT`), `submission/converter.py`, `src/make_byod_images.py` + `submission/images/`, `submission/gold.jsonl`, `submission/report.md`.
- Điều đã hiểu được: tọa độ box của VLM phụ thuộc quy ước (scale × thứ tự trục) nên phải dò bằng ảnh có gold trước khi tin; một quyết định chỉ đáng tin khi có vùng bằng chứng đúng đi kèm (decision đúng nhưng box sai là lỗi nguy hiểm nhất); chữ trong ảnh là dữ liệu không tin cậy, không phải lệnh — cần cả prompt Zero-Trust lẫn bộ dò injection riêng; giảm `max_pixels` tiết kiệm token/latency nhưng tới một mức thì vùng hư hại nhỏ biến mất.
- Khó khăn và cách xử lý: làm một mình nên phải gánh cả hạ tầng lẫn dữ liệu — tự sinh ảnh hư hại bằng code (không có ảnh thùng hàng thật), dùng ảnh chụp màn hình app từ Mobbin cho hoá đơn/xác nhận giao hàng và làm mờ PII; máy local không đủ đĩa để chạy model nên host trên Colab T4 qua ngrok và chạy mọi bước trong một phiên để tránh URL ngrok đổi.
