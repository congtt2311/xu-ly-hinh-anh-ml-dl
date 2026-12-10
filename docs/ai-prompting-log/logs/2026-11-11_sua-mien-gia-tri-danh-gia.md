# Sửa lỗi miền giá trị đầu vào khi đánh giá mô hình

> **Mục log tái dựng.** Viết lại sau khi thực hiện, dựa trên lịch sử Git (commit có `Co-authored-by: Copilot`). Prompt là diễn đạt lại theo ý, **không phải nguyên văn**.

- **Ngày:** 2026-11-11
- **Người thực hiện:** Trương Thành Công
- **Công cụ AI:** GitHub Copilot
- **Hạng mục:** Đánh giá
- **Loại log:** Tái dựng

## 1. Mục tiêu

PSNR của NAFNet thấp bất thường. Nghi ngờ chuẩn hoá đầu vào sai giữa các mô hình.

## 2. Prompt

```text
PSNR của NAFNet thấp hơn nhiều so với công bố. Kiểm tra predict_nafnet và predict_deblurgan
trong scripts/evaluate_deblurring.py: mỗi mô hình mong đợi đầu vào ở miền [0,1] hay [-1,1]?
Sửa cho đúng và viết test kiểm tra.
```

```text
Rà lại tài liệu và báo cáo HTML cho khớp tham số dòng lệnh hiện tại (--method both).
```

## 3. Phản hồi của AI (tóm tắt)

- Chỉ ra phép biến đổi `mul(2).sub(1)` (sang [-1,1]) bị đặt nhầm vào NAFNet; NAFNet dùng [0,1], DeblurGAN dùng [-1,1].
- Chuyển phép biến đổi sang đúng hàm, thêm test trong `tests/test_evaluate_deblurring.py`.
- Sửa `--method all` thành `--method both` trong báo cáo.

## 4. Kết quả áp dụng

- Commit: `dff039b`

## 5. Kiểm chứng

- [x] Chạy `python -m pytest -q`
- [x] Đánh giá lại trên vài ảnh test, PSNR tăng về mức hợp lý

## 6. Nhận xét

Mô tả triệu chứng cụ thể (PSNR thấp bất thường) và chỉ đúng hàm nghi ngờ giúp AI tìm lỗi nhanh.
