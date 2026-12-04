# GoPro Motion Deblurring and Blur Classification

Đồ án dùng **NAFNet** để khôi phục ảnh mờ chuyển động và **Random Forest** để phân loại mức độ mờ (nhẹ, trung bình, nặng). Random Forest chỉ phân loại, không thay thế bước khử mờ của NAFNet.

## 1. Dữ liệu

Giải nén GoPro Large vào `data/raw/GOPRO_Large/`. Manifest dự án có 3.214 cặp ảnh blur/sharp:

| Split | Số cặp |
|---|---:|
| Train | 1.923 |
| Validation | 180 |
| Test | 1.111 |

Tạo hoặc cập nhật manifest:

```powershell
python data\scripts\prepare_gopro.py
```

Tập test được giữ riêng, không dùng để huấn luyện.

## 2. Thuật toán và đánh giá

- **NAFNet (Deep Learning):** khôi phục ảnh; đánh giá bằng PSNR, SSIM và thời gian suy luận.
- **Random Forest (Machine Learning):** phân loại ba mức độ mờ từ đặc trưng ảnh; đánh giá bằng accuracy, Macro-F1 và thời gian suy luận.

Nhãn Random Forest được tạo tự động từ MSE của từng cặp blur/sharp. Ngưỡng phân loại được tính từ train; nhãn này là proxy, không phải đánh giá chủ quan của con người.

## 3. Cấu trúc dự án

```text
.
├── app.py
├── config.py
├── generate_report.py
├── requirements.txt
├── data/
│   ├── raw/GOPRO_Large/           # Dataset gốc, không đưa lên Git
│   ├── processed/                 # Manifest
│   └── scripts/                   # Chuẩn bị dữ liệu và EDA
├── docs/
│   ├── description/               # Đặc tả, thiết kế và tài liệu thuật toán
│   ├── images/                    # Biểu đồ và confusion matrix
│   └── report/                    # Báo cáo HTML
├── models/
│   └── algorithms/                # NAFNet, Random Forest và kiến trúc NAFNet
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
├── tests/
├── checkpoints/                   # Checkpoint Random Forest
├── weights/                       # Checkpoint NAFNet
├── results/                       # Kết quả hiện tại, tạo khi chạy
└── archive/                       # Đồ án và kết quả thí nghiệm cũ
```

## 4. Cài đặt

```powershell
python -m pip install -r requirements.txt
```

NAFNet được đóng gói cùng mã nguồn dự án và không cần cài BasicSR. Cài phiên bản PyTorch phù hợp với Python và CPU/GPU của máy.

## 5. Huấn luyện

```powershell
python scripts\train_nafnet.py --epochs 50 --device auto
python scripts\train_blur_classifier.py
```

Huấn luyện NAFNet dùng tối đa 4 CPU threads mặc định; có thể điều chỉnh bằng `--num-threads`. Ảnh được crop trước khi chuyển sang tensor float để giảm RAM tiền xử lý; mặc định dùng 50 epochs và giữ nguyên kích thước mô hình. Huấn luyện trên CPU vẫn có thể mất nhiều ngày.

Checkpoint mặc định:

- NAFNet: `weights/NAFNet-GoPro-width32.pth`
- Random Forest: `checkpoints/random_forest_blur_classifier.joblib`

## 6. Đánh giá và demo

Đánh giá cả hai thuật toán trên cùng tập test:

```powershell
python scripts\evaluate_deblurring.py --method both
```

Chọn riêng một thuật toán với `--method nafnet` hoặc `--method random_forest`. Chạy demo gallery ba ảnh:

```powershell
python scripts\evaluate_deblurring.py --method both --demo --limit 3
```

Kết quả nằm trong `results/gopro_test_metrics.csv` và `results/gopro_test_metrics_summary.csv`. PSNR/SSIM chỉ có ý nghĩa cho NAFNet; accuracy/Macro-F1 chỉ có ý nghĩa cho Random Forest.

Tạo confusion matrix và báo cáo theo lớp:

```powershell
python scripts\visualize.py
```

Chạy ứng dụng Streamlit:

```powershell
streamlit run app.py
```

## 7. Báo cáo

Sinh lại báo cáo HTML:

```powershell
python generate_report.py
```

Mở `docs/report/index.html`. Báo cáo chỉ hiển thị kết quả của NAFNet và Random Forest. Dữ liệu cũ được lưu riêng trong `archive/`.

## 8. Kiểm tra

Từ thư mục gốc, chạy toàn bộ kiểm thử bằng:

```powershell
python -m pytest -q
```

Không chạy từng file `.py` trong `src/`, `models/` hoặc `tests/` như chương trình độc lập. Đây là các module được chương trình chính import; riêng test phải chạy qua `pytest`.
