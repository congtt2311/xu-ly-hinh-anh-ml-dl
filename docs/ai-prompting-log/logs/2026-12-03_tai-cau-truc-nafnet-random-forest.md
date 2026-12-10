# Tái cấu trúc dự án quanh NAFNet và Random Forest

> **Mục log tái dựng.** Viết lại sau khi thực hiện, dựa trên lịch sử Git (commit có `Co-authored-by: Copilot`). Prompt là diễn đạt lại theo ý, **không phải nguyên văn**.

- **Ngày:** 2026-12-03
- **Người thực hiện:** Trương Thành Công
- **Công cụ AI:** GitHub Copilot
- **Hạng mục:** NAFNet / Random Forest / Cấu trúc mã
- **Loại log:** Tái dựng

## 1. Mục tiêu

Đồ án yêu cầu một thuật toán Deep Learning và một thuật toán Machine Learning. Giữ NAFNet (DL), thêm Random Forest (ML) phân loại mức độ mờ, chuyển Wiener Filter, DeblurGAN và mã cũ vào `archive/`.

## 2. Prompt

```text
Tái cấu trúc dự án chỉ còn hai thuật toán: NAFNet để khử mờ và Random Forest để phân loại
mức độ mờ (nhẹ, trung bình, nặng). Chuyển Wiener Filter, DeblurGAN và mã CIFAR-10 cũ vào archive/.
```

```text
Viết src/blur_classifier.py trích đặc trưng ảnh (variance of Laplacian, gradient, phổ tần số...)
và scripts/train_blur_classifier.py huấn luyện Random Forest. Nhãn tạo tự động từ MSE giữa
ảnh blur và sharp; ngưỡng chia 3 lớp chỉ tính trên tập train để tránh rò rỉ dữ liệu.
```

```text
Thêm --method nafnet|random_forest|both vào evaluate_deblurring.py, viết scripts/visualize.py
vẽ confusion matrix, và cập nhật app.py, README, tài liệu thuật toán.
```

## 3. Phản hồi của AI (tóm tắt)

- Tạo `models/algorithms/Random_Forest.py`, `src/blur_classifier.py`, `scripts/train_blur_classifier.py`, `scripts/visualize.py`.
- Xoá `train.py`, `predict.py`, `src/wiener.py`, `DeblurGAN.py`...; lưu kết quả cũ trong `archive/`.
- Viết lại `app.py`, README và tài liệu `2.Random Forest.md`.

## 4. Kết quả áp dụng

- Commit: `c1cbb2d` (63 file thay đổi)

## 5. Kiểm chứng

- [x] Chạy `python -m pytest -q`
- [x] Huấn luyện Random Forest, kiểm tra accuracy/Macro-F1 và confusion matrix
- [x] Xác nhận tập test không dùng để chọn ngưỡng

## 6. Nhận xét

Thay đổi lớn nên chia prompt theo từng phần. Cần ghi rõ trong tài liệu rằng nhãn MSE chỉ là proxy, không phải đánh giá của con người.
