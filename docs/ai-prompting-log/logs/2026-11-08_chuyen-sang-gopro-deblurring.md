# Chuyển đề tài sang khử mờ GoPro và so sánh mô hình

> **Mục log tái dựng.** Viết lại sau khi thực hiện, dựa trên lịch sử Git (commit có `Co-authored-by: Copilot`). Prompt là diễn đạt lại theo ý, **không phải nguyên văn**.

- **Ngày:** 2026-11-08
- **Người thực hiện:** Trương Thành Công
- **Công cụ AI:** GitHub Copilot
- **Hạng mục:** Dữ liệu / Đánh giá
- **Loại log:** Tái dựng

## 1. Mục tiêu

Chuyển đề tài sang khử mờ chuyển động trên bộ GoPro, chuẩn bị dữ liệu và khung so sánh các mô hình nhóm đã thêm (Wiener Filter, DeblurGAN, NAFNet).

## 2. Prompt

```text
Dự án chuyển sang bài toán motion deblurring với dataset GoPro Large.
Viết script tạo manifest các cặp ảnh blur/sharp theo split train/test,
và một script so sánh các mô hình khử mờ bằng PSNR, SSIM.
```

```text
Dọn các file dữ liệu và tài liệu cũ của super-resolution (SRCNN, SRGAN, VDSR) không còn dùng.
```

## 3. Phản hồi của AI (tóm tắt)

- Đề xuất cấu trúc manifest CSV (đường dẫn blur, sharp, split).
- Sinh mã đánh giá PSNR/SSIM chung cho nhiều phương pháp.
- Liệt kê file cũ có thể xoá.

## 4. Kết quả áp dụng

- Commit: `fa92c37`, `1adbf7d`, `c492c3b`

## 5. Kiểm chứng

- [x] Kiểm tra số cặp ảnh trong manifest khớp với thư mục dữ liệu
- [x] Rà lại danh sách file trước khi xoá

## 6. Nhận xét

Cần tự kiểm tra danh sách file AI đề xuất xoá để tránh mất tài liệu của thành viên khác.
