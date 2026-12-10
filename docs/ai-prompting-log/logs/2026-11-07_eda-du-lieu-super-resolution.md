# EDA và chuẩn bị dữ liệu super-resolution

> **Mục log tái dựng.** Viết lại sau khi thực hiện, dựa trên lịch sử Git (commit có `Co-authored-by: Copilot`). Prompt là diễn đạt lại theo ý, **không phải nguyên văn**.

- **Ngày:** 2026-11-07
- **Người thực hiện:** Trương Thành Công
- **Công cụ AI:** GitHub Copilot
- **Hạng mục:** Dữ liệu
- **Loại log:** Tái dựng

## 1. Mục tiêu

Ở giai đoạn đầu, đề tài là super-resolution. Cần script phân tích khám phá dữ liệu (EDA) và chuẩn bị dữ liệu cho bài toán này.

## 2. Prompt

```text
Viết script Python data/scripts/eda.py để phân tích bộ dữ liệu ảnh super-resolution từ file CSV:
thống kê số lượng ảnh, kích thước, tỉ lệ khung hình, phân bố độ sáng, và vẽ biểu đồ minh hoạ.
Cập nhật data/README.md mô tả cách chạy.
```

```text
Viết script chuẩn bị dữ liệu: đọc CSV, chia train/validation/test và lưu manifest.
```

## 3. Phản hồi của AI (tóm tắt)

- Sinh `data/scripts/eda.py` (~430 dòng) gồm các hàm thống kê và vẽ biểu đồ.
- Bổ sung hướng dẫn trong `data/README.md`.

## 4. Kết quả áp dụng

- Commit: `d9170f1`, `010f94a`
- Phần này sau đó bị loại khi nhóm chuyển sang bài toán khử mờ GoPro.

## 5. Kiểm chứng

- [x] Chạy script trên dữ liệu thật và xem biểu đồ đầu ra

## 6. Nhận xét

AI viết nhanh phần EDA lặp lại nhiều, nhưng đề tài thay đổi nên phần lớn mã không được dùng tiếp. Nên chốt đề tài trước khi sinh nhiều mã.
