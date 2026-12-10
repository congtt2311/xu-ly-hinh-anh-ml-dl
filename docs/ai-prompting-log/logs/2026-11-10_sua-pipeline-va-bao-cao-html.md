# Sửa pipeline khử mờ, chọn NAFNet làm mô hình chính, thêm báo cáo HTML

> **Mục log tái dựng.** Viết lại sau khi thực hiện, dựa trên lịch sử Git (commit có `Co-authored-by: Copilot`). Prompt là diễn đạt lại theo ý, **không phải nguyên văn**.

- **Ngày:** 2026-11-10
- **Người thực hiện:** Trương Thành Công
- **Công cụ AI:** GitHub Copilot
- **Hạng mục:** NAFNet / Đánh giá / Báo cáo
- **Loại log:** Tái dựng

## 1. Mục tiêu

Pipeline đánh giá chạy lỗi khi đổi sang manifest GoPro; cần báo cáo trình bày kết quả và gallery ảnh demo.

## 2. Prompt

```text
evaluate.py đang dùng GoProDataset và TEST_PATH cũ. Sửa để đọc từ manifest,
thêm tham số --manifest, --limit, --patch-size (0 = ảnh gốc) và kiểm tra giá trị âm.
```

```text
Viết generate_report.py và src/report.py sinh báo cáo HTML nhiều trang:
dữ liệu, pipeline đặc trưng, huấn luyện, đánh giá. Báo cáo không được khẳng định
đã huấn luyện nếu không tìm thấy checkpoint.
```

```text
Đặt NAFNet làm mô hình khử mờ chính trong config và báo cáo.
Thêm tuỳ chọn --demo vào evaluate_deblurring.py để xuất gallery HTML ảnh blur / kết quả / sharp.
```

## 3. Phản hồi của AI (tóm tắt)

- Sửa `evaluate.py`, `config.py`, `scripts/gopro_dataset.py`.
- Sinh 5 trang HTML trong `docs/report/` và hàm gallery demo.

## 4. Kết quả áp dụng

- Commit: `7413740`, `87d6cdf`, `ec29462`

## 5. Kiểm chứng

- [x] Chạy đánh giá với `--limit` nhỏ
- [x] Mở báo cáo HTML trên trình duyệt

## 6. Nhận xét

Yêu cầu rõ "không khẳng định kết quả khi không có checkpoint" giúp báo cáo không bị số liệu giả.
