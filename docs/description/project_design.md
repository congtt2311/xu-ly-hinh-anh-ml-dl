# THIẾT KẾ DỰ ÁN — KHỬ MỜ VÀ PHÂN LOẠI MỨC ĐỘ MỜ ẢNH

## BÀI THỰC HÀNH XỬ LÝ ẢNH, HỌC MÁY VÀ HỌC SÂU

---

### 1. WHAT — DỰ ÁN LÀM GÌ?

- **Bài toán:** Khôi phục ảnh rõ từ ảnh mờ chuyển động và phân loại mức độ mờ của ảnh đầu vào.
- **Đầu vào:** Ảnh RGB blur; ảnh sharp tương ứng chỉ dùng huấn luyện và đánh giá.
- **Đầu ra:**
  - NAFNet tạo ảnh đã khử mờ.
  - Random Forest dự đoán mức độ mờ nhẹ/trung bình/nặng cùng độ tin cậy; không tạo ảnh khử mờ.
- **Dữ liệu:** GoPro Large, manifest có 1.923 cặp train, 180 validation, 1.111 test. Các sequence được tách giữa các split.
- **Phạm vi:** Huấn luyện, đánh giá, demo Streamlit và báo cáo HTML. Không triển khai dịch vụ production hoặc xử lý video thời gian thực.

### 2. WHY — TẠI SAO CHỌN CÁCH TIẾP CẬN NÀY?

- GoPro có cặp ảnh blur/sharp căn chỉnh để huấn luyện NAFNet và tạo nhãn proxy cho bộ phân loại.
- NAFNet là mô hình Deep Learning trực tiếp giải quyết bài toán tái tạo ảnh.
- Random Forest bổ sung thành phần Machine Learning truyền thống để ước lượng mức độ mờ bằng đặc trưng ảnh có thể giải thích.
- Nhãn mức độ mờ được xác định từ MSE của từng cặp blur/sharp; ngưỡng phân loại lấy từ train. Đây là nhãn proxy chứ không phải đánh giá của con người.
- PSNR/SSIM đo chất lượng ảnh NAFNet; accuracy/Macro-F1 đo chất lượng phân loại Random Forest. Không gộp các chỉ số này để xếp hạng hai thuật toán.

### 3. WHICH / WHEN / WHERE — DÙNG GÌ, THEO TRÌNH TỰ NÀO, Ở ĐÂU?

#### WHICH — Công cụ, thuật toán và tiêu chí

| Thành phần | Lựa chọn | Vai trò |
|---|---|---|
| Ngôn ngữ | Python | Pipeline dữ liệu, huấn luyện và đánh giá |
| Mạng khử mờ | NAFNet/PyTorch (mã kiến trúc trong dự án) | Tạo ảnh đã khôi phục |
| Bộ phân loại | Random Forest qua scikit-learn | Phân loại mức độ mờ từ đặc trưng ảnh |
| Đọc và ghi ảnh | Pillow, OpenCV, NumPy | Nạp cặp ảnh, trích đặc trưng và lưu kết quả |
| Chỉ số NAFNet | PSNR, SSIM, latency | Đo chất lượng/tốc độ khôi phục |
| Chỉ số Random Forest | Accuracy, Macro-F1, latency | Đo chất lượng/tốc độ phân loại |
| Demo/báo cáo | Streamlit, HTML | Trình diễn và trình bày kết quả |

#### WHEN — Các giai đoạn

1. Tạo manifest GoPro và xác nhận split theo sequence.
2. Huấn luyện NAFNet trên cặp blur/sharp; chọn checkpoint theo validation loss.
3. Tính MSE cặp train, lấy hai ngưỡng phân vị, trích đặc trưng ảnh và huấn luyện Random Forest.
4. Đánh giá NAFNet và Random Forest riêng theo nhóm chỉ số tương ứng trên split test.
5. Sinh gallery demo và báo cáo HTML.

#### WHERE — Cấu trúc mã nguồn

```text
.
├── app.py
├── config.py
├── data/
│   ├── raw/GOPRO_Large/
│   ├── processed/gopro_manifest.csv
│   └── scripts/                    # Chuẩn bị dữ liệu và EDA
├── docs/
│   ├── description/algorithms/     # NAFNet.md và Random Forest.md
│   └── report/                     # Báo cáo HTML
├── models/algorithms/
│   ├── NAFNet.py
│   ├── nafnet_arch.py
│   └── Random_Forest.py            # Wrapper inference ảnh đơn
├── scripts/
│   ├── gopro_dataset.py
│   ├── train_nafnet.py
│   ├── train_blur_classifier.py
│   ├── evaluate_deblurring.py
│   └── visualize.py
├── src/
│   ├── blur_classifier.py
│   ├── metrics.py
│   └── report.py
├── checkpoints/                    # Checkpoint Random Forest
├── weights/                        # Checkpoint NAFNet
├── results/                         # Kết quả hiện tại, sinh khi chạy
└── archive/                         # Đồ án và kết quả thí nghiệm cũ
```

### 4. HOW — LUỒNG XỬ LÝ

#### Bước 1: Chuẩn bị dữ liệu

- Đọc GoPro Large từ `data/raw/GOPRO_Large/`.
- Tạo `data/processed/gopro_manifest.csv`, ghép cặp blur/sharp và giữ split train/valid/test.

#### Bước 2: Huấn luyện NAFNet

- Đọc ảnh RGB, chuẩn hóa về `[0, 1]`, crop train đồng bộ.
- Tối ưu L1 loss bằng AdamW; lưu checkpoint có validation loss tốt nhất tại `weights/NAFNet-GoPro-width32.pth`.

#### Bước 3: Huấn luyện Random Forest

- Trích đặc trưng độ sáng, Laplacian và gradient từ ảnh blur.
- Dùng MSE của ảnh blur/sharp trên train để tạo ba nhãn proxy; fit ngưỡng chỉ trên train.
- Huấn luyện 300 cây quyết định và lưu tại `checkpoints/random_forest_blur_classifier.joblib`.

#### Bước 4: Đánh giá

- NAFNet: PSNR, SSIM và latency trên ảnh test.
- Random Forest: nhãn tham chiếu MSE, accuracy, Macro-F1 và latency trên ảnh test.
- Kết quả từng ảnh và tổng hợp được ghi vào `results/gopro_test_metrics.csv` và `results/gopro_test_metrics_summary.csv`.
- Biểu đồ và confusion matrix được tạo bằng `python scripts\visualize.py`.

#### Bước 5: Demo và báo cáo

- `app.py` nhận ảnh blur, hiển thị đầu ra NAFNet và mức mờ dự đoán nếu đã có checkpoint RF.
- `generate_report.py` sinh các trang HTML; chỉ hiển thị chỉ số tương ứng với từng thuật toán.

### 5. CÁCH CHẠY

Từ thư mục gốc:

```powershell
# Tạo manifest GoPro
python data\scripts\prepare_gopro.py

# Huấn luyện NAFNet
python scripts\train_nafnet.py --epochs 100 --device auto

# Huấn luyện Random Forest
python scripts\train_blur_classifier.py

# Đánh giá cả hai thuật toán trên tập test
python scripts\evaluate_deblurring.py --method both

# Tạo demo nhỏ
python scripts\evaluate_deblurring.py --method both --demo --limit 3

# Sinh báo cáo HTML hoặc chạy giao diện
python generate_report.py
streamlit run app.py
```

NAFNet cần checkpoint để khử mờ; Random Forest cần checkpoint riêng để phân loại. Có thể chạy từng thuật toán bằng `--method nafnet` hoặc `--method random_forest`.

### Tài liệu tham khảo

1. Nah, S., Kim, T. H., & Lee, K. M. (2017). “Deep Multi-scale Convolutional Neural Network for Dynamic Scene Deblurring,” CVPR 2017.
2. Chen, L. et al. (2022). “Simple Baselines for Image Restoration,” ECCV 2022. https://arxiv.org/abs/2204.04676
3. Breiman, L. (2001). “Random Forests,” *Machine Learning*, 45, 5–32.
