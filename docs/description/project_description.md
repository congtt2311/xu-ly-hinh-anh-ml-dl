# ĐẶC TẢ ĐỒ ÁN: HỆ THỐNG KHỬ MỜ VÀ PHÂN LOẠI MỨC ĐỘ MỜ

## 1. Project Name

Hệ thống khử mờ ảnh chuyển động bằng NAFNet và phân loại mức độ mờ bằng Random Forest.

## 2. Problem

Ảnh bị mờ do chuyển động mất chi tiết và giảm khả năng quan sát. Đồ án xây dựng pipeline gồm:

- **NAFNet (Deep Learning):** khôi phục ảnh RGB bị mờ thành ảnh rõ.
- **Random Forest (Machine Learning):** phân loại ảnh thành mức mờ nhẹ, trung bình hoặc nặng dựa trên đặc trưng ảnh.

Random Forest là bộ phân loại hỗ trợ phân tích; nó không trực tiếp khử mờ. Hai thuật toán có đầu ra khác nhau và được đánh giá bằng các nhóm chỉ số riêng.

- **Dữ liệu:** GoPro Large, manifest hiện có 3.214 cặp ảnh: 1.923 train, 180 validation và 1.111 test.
- **Đường dẫn:** Ảnh trong `data/raw/GOPRO_Large/`; manifest tại `data/processed/gopro_manifest.csv`.

## 3. Target User

- Giảng viên và sinh viên cần thực hành khử mờ ảnh, học sâu và học máy truyền thống.
- Người dùng muốn khôi phục ảnh đơn hoặc xem dự đoán mức độ mờ.
- Người thực hiện nghiên cứu muốn đánh giá mô hình trên cùng split GoPro có thể tái chạy.

## 4. Input / Output

- **Đầu vào:** Ảnh RGB bị mờ do chuyển động.
- **Đầu ra NAFNet:** Ảnh RGB đã khôi phục, giữ nguyên kích thước đầu vào.
- **Đầu ra Random Forest:** Mức độ mờ `Nhẹ`, `Trung bình` hoặc `Nặng` và độ tin cậy dự đoán.
- **Khi có ảnh sharp tham chiếu:** Hệ thống tính PSNR/SSIM cho NAFNet; Random Forest được đánh giá bằng accuracy và Macro-F1 trên tập có nhãn tham chiếu.

## 5. Core Features

- Tạo manifest GoPro với split train/validation/test tách theo sequence.
- Huấn luyện NAFNet trên cặp ảnh blur/sharp.
- Trích đặc trưng ảnh và huấn luyện Random Forest phân loại mức độ mờ.
- Khử mờ và phân loại ảnh đơn qua `app.py`.
- Đánh giá trên tập test, lưu CSV theo ảnh và tổng hợp; sinh báo cáo HTML.

Các thành phần chính:

- `scripts/train_nafnet.py`: huấn luyện NAFNet.
- `scripts/train_blur_classifier.py`: tạo nhãn proxy từ MSE cặp ảnh và huấn luyện Random Forest.
- `scripts/evaluate_deblurring.py`: đánh giá NAFNet bằng PSNR/SSIM và Random Forest bằng accuracy/Macro-F1.
- `src/blur_classifier.py`: trích đặc trưng, tạo nhãn mức độ mờ và dự đoán Random Forest.
- `models/algorithms/NAFNet.py`: wrapper inference NAFNet.
- `models/algorithms/nafnet_arch.py`: kiến trúc NAFNet, không phụ thuộc BasicSR.
- `models/algorithms/Random_Forest.py`: wrapper inference Random Forest cho ảnh đơn.
- `app.py`: giao diện Streamlit.
- `src/metrics.py`: các chỉ số ảnh.
- `src/report.py` và `generate_report.py`: sinh báo cáo HTML.

## 6. Technology Constraints

- **Ngôn ngữ/thư viện:** Python, PyTorch, scikit-learn, OpenCV, NumPy, scikit-image, Pillow, Streamlit.
- **Checkpoint NAFNet:** `weights/NAFNet-GoPro-width32.pth`.
- **Checkpoint Random Forest:** `checkpoints/random_forest_blur_classifier.joblib`.
- Các nhãn độ mờ của Random Forest là nhãn proxy suy ra từ MSE cặp blur/sharp; hai ngưỡng phân loại được tính từ split train. Không sử dụng ảnh sharp lúc dự đoán.
- Khởi chạy giao diện:

  ```powershell
  streamlit run app.py
  ```

## 7. Algorithm / Evaluation

### A. Thuật toán

1. **NAFNet — khôi phục ảnh**
   - Mạng encoder-decoder với NAFBlock, SimpleGate, SCA và skip connection.
   - Học ánh xạ trực tiếp từ ảnh blur sang ảnh sharp bằng loss L1.

2. **Random Forest — phân loại mức độ mờ**
   - Dùng đặc trưng độ sáng, phương sai Laplacian và gradient của ảnh blur.
   - Nhãn train/validation/test được tạo từ MSE của cặp ảnh blur/sharp; các ngưỡng phân lớp chỉ fit trên tập train.
   - Đầu ra là một trong ba mức `Nhẹ`, `Trung bình`, `Nặng`; thuật toán không tạo ảnh đã khử mờ.

### B. Đánh giá

- **NAFNet:** PSNR, SSIM và latency trên cùng ảnh test; cao hơn thường tốt hơn với PSNR/SSIM, thấp hơn tốt hơn với latency.
- **Random Forest:** Accuracy, Macro-F1 và latency; không đánh giá bằng PSNR/SSIM vì không tái tạo ảnh.
- **Tính công bằng:** Tập test được giữ riêng; báo cáo số ảnh và thiết bị. Không dùng kết quả CSV của thí nghiệm cũ làm kết quả của hai thuật toán hiện tại.

---

## Tài liệu tham khảo

1. Chen, L. et al. (2022). *Simple Baselines for Image Restoration*. ECCV 2022. https://arxiv.org/abs/2204.04676
2. Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32.
3. Nah, S., Kim, T. H., & Lee, K. M. (2017). *Deep Multi-scale Convolutional Neural Network for Dynamic Scene Deblurring*. CVPR 2017.
