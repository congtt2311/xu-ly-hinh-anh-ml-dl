# PROJECT METHODOLOGY: Khử mờ ảnh chuyển động GoPro bằng NAFNet và phân loại mức độ mờ bằng Random Forest

> **Phạm vi tài liệu.** Tài liệu này chuyển 13 mục trong bài giảng "Quy trình xây dựng mô hình học máy" thành quy trình chính thức cho đề tài, rồi đối chiếu quy trình đó với mã nguồn hiện tại của repository.
>
> **Trạng thái.** Mới là tài liệu phương pháp. Chưa có dòng code nào được sửa. Mục 5 liệt kê các thay đổi đề xuất, và mỗi thay đổi đều cần được duyệt trước khi làm.
>
> **Quy ước độ tin cậy.**
> - **[Đã kiểm tra]**: đã đọc trực tiếp trong code hoặc file kết quả của repository.
> - **[Cần đối chiếu]**: lấy theo cấu hình hoặc tài liệu gốc của NAFNet, nhưng chưa mở file YAML gốc để xác nhận từng dòng.
> - **[Chưa xác minh]**: chưa chạy, chưa đo.

---

## 0. Hai bài toán trong đề tài

Đề tài gồm **hai bài toán học có giám sát độc lập**. Không được trộn lẫn quy trình của hai bài toán này.

| | Nhánh A: NAFNet | Nhánh B: Random Forest |
|---|---|---|
| Loại học | Supervised Deep Learning | Supervised Machine Learning |
| Bài toán | **Khôi phục ảnh (image-to-image regression)**: khử mờ chuyển động | **Phân loại 3 lớp** mức độ mờ: Nhẹ / Trung bình / Nặng |
| Đầu vào | Ảnh mờ RGB H×W×3, giá trị [0, 1] | Vector 6 đặc trưng thủ công tính từ ảnh mờ |
| Nhãn / mục tiêu | Ảnh nét tương ứng (ground truth), cùng kích thước | Nhãn proxy tạo từ MSE(ảnh mờ, ảnh nét) |
| Đầu ra | Ảnh đã khôi phục H×W×3 | 1 trong 3 lớp và xác suất từng lớp |
| Chỉ số | PSNR, SSIM (so với ảnh nét) | Accuracy, Precision, Recall, F1, Macro-F1 |
| Đặc trưng thủ công | **Không cần**: mạng tự học biểu diễn | **Bắt buộc**: Laplacian, gradient Sobel, độ sáng |

**Phân biệt với các bài toán gần:**
- **Khử nhiễu (denoising)**: bỏ thành phần ngẫu nhiên cộng thêm vào điểm ảnh.
- **Khử mờ (deblurring)**: đảo ngược quá trình "trải" mỗi điểm sáng theo quỹ đạo chuyển động.
- **Siêu phân giải (super-resolution)**: tăng số điểm ảnh.

Ba bài toán này khác nhau về mô hình suy giảm ảnh. Vì vậy cấu hình NAFNet cho bộ SIDD (khử nhiễu) **không phải** cấu hình cho GoPro (khử mờ).

**Không dùng học tăng cường (Reinforcement Learning).** Đề tài không có tác tử, không có môi trường tương tác tuần tự, không có phần thưởng.

---

## 1. Phân loại 13 mục của bài giảng

Ký hiệu: **TT** = áp dụng trực tiếp · **ĐC** = cần điều chỉnh cho Deep Learning và xử lý ảnh · **KPH** = không phù hợp với đề tài

| # | Mục bài giảng | Phân loại | Áp dụng cho NAFNet (A) | Áp dụng cho Random Forest (B) |
|---|---|---|---|---|
| 1 | Xác định loại bài toán: có nhãn, không nhãn, hay có phần thưởng | **TT** | Có nhãn: cặp mờ–nét | Có nhãn proxy |
| 2 | Ba trụ cột: supervised / unsupervised / reinforcement | **TT** | Supervised | Supervised |
| 3 | Không tự ý gán nhãn thủ công khi dữ liệu không có nhãn | **ĐC** | Không áp dụng: nhãn là ảnh nét chụp thật | **Áp dụng mạnh.** Nhãn mức mờ được tạo bằng công thức MSE, tức nhãn proxy. Phải nói rõ điều này, và kiểm chứng nhãn trên một mẫu nhỏ nếu có thể (mục 4.B) |
| 4 | Quy trình chọn nhánh thuật toán | **TT** | Khôi phục ảnh → mạng image-to-image | Dữ liệu bảng 6 cột → mô hình cây hoặc tuyến tính |
| 5 | Khảo sát không gian dữ liệu: cấu trúc, phân phối, tương quan | **ĐC** | Khảo sát **ảnh**: kích thước, số cặp, khớp mờ–nét, phân bố PSNR ảnh mờ, độ sắc nét. **Không** tính tương quan giữa từng điểm ảnh | **TT**: histogram, boxplot từng đặc trưng theo lớp; Spearman giữa 6 đặc trưng |
| 6 | Quy tắc ra quyết định cho dữ liệu số / phi số (điền khuyết) | **ĐC** | Không có giá trị thiếu trong ảnh. Thay bằng **kiểm tra cặp thiếu hoặc hỏng** và loại cả cặp | Đặc trưng luôn tính được, nên không có giá trị thiếu. Chỉ cần kiểm tra NaN hoặc vô cùng |
| 7 | Outlier, điền khuyết, feature scaling, encoding, mất cân bằng | **ĐC** (từng ý xem bên dưới) | | |
| 7a | Outlier (IQR: chặn ngưỡng, loại bỏ, biến đổi) | **ĐC** | **Không** cắt hay loại điểm ảnh theo IQR. Ảnh rất mờ là dữ liệu hợp lệ, không phải outlier. Chỉ loại **cặp lỗi** (lệch khung, hỏng file) | Kiểm tra đặc trưng cực trị. Random Forest ít nhạy outlier vì tách theo ngưỡng, nên **không bắt buộc** xử lý |
| 7b | Feature scaling (min-max, standardization) | **ĐC** | Chuẩn hóa **cố định** /255 về [0, 1]. Đây là min-max với min và max tự nhiên của ảnh 8-bit, không tính từ dữ liệu, nên không có rò rỉ. **Không** tính mean/std từ tập test | **Không cần**: cây quyết định không dựa trên khoảng cách. Lấy log để giảm độ lệch phân phối là lựa chọn mô tả dữ liệu, không phải scaling |
| 7c | Encoding (label, one-hot, target, frequency) | **ĐC** | Không có biến phân loại | Nhãn đích Nhẹ/TB/Nặng mã hóa 0/1/2. Đây là mã hóa **biến đích**, không phải đặc trưng, nên không tạo khoảng cách giả |
| 7d | Mất cân bằng dữ liệu (tăng mẫu, trọng số lớp, metric phù hợp) | **ĐC** | **Không** áp dụng SMOTE hay tăng mẫu kiểu dữ liệu bảng lên ảnh. Mất cân bằng ở đây là **mất cân bằng về độ khó**: ít cảnh mờ nặng. Xử lý bằng phân tích kết quả theo mức mờ | Tập train cân bằng **do cách tạo nhãn** (chia ba theo phân vị), nên `class_weight` gần như không có tác dụng. Test lệch nhẹ (332/422/357) → báo cáo **Macro-F1** |
| 7e | Mất cân bằng mật độ (unsupervised), phần thưởng hiếm (RL) | **KPH** | Không có phân cụm, không có RL | Như A |
| 8 | Feature engineering (construction, aggregation, thời gian, hình học) | **ĐC** | **Không bắt buộc**: tầng tích chập tự học đặc trưng | **Trọng tâm**: 6 đặc trưng thuộc loại construction (Laplacian, gradient) và aggregation (trung bình, phương sai trên toàn ảnh). Đặc trưng phải tính được khi suy luận: chỉ từ ảnh mờ |
| 9 | Chia dữ liệu trước; fit trên train, transform test; stratified / time split | **ĐC** | Chia theo **nhóm = chuỗi video** (group split), không chia ngẫu nhiên theo ảnh hay theo mảnh. Giữ nguyên tập test gốc của GoPro | Dùng **đúng cách chia của nhánh A**. Ngưỡng tạo nhãn chỉ fit trên train, rồi áp lên valid và test |
| 10 | Baseline thinking | **TT** | Baseline 1: ảnh mờ giữ nguyên. Baseline 2: lọc Wiener. Mốc tham khảo: weights NAFNet chính thức | Baseline: luôn đoán lớp đông nhất. Nên thêm: hồi quy logistic và ngưỡng đơn trên phương sai Laplacian |
| 11 | Không có thuật toán tốt nhất; chọn theo mục tiêu và ràng buộc | **TT** | Ràng buộc: laptop, GPU tích hợp. Chọn NAFNet vì chi phí tính thấp so với chất lượng | So sánh ít nhất 2–3 mô hình trên cùng cách chia |
| 12 | Bias và variance | **ĐC** | Chẩn đoán bằng **learning curve**: L1 train và PSNR valid theo epoch. Mô hình hiện tại thuộc dạng **underfitting** (bias cao): cả train lẫn valid đều còn cải thiện | Dùng learning curve theo số mẫu; so sánh độ sâu cây |
| 13 | Đánh giá quá trình học của agent | **KPH** (về RL) | Ý **"nhiều seed, trung bình ± độ lệch chuẩn"** thì **áp dụng được** | Như A |

**Nguyên tắc giữ nguyên từ bài giảng:** (1) chia dữ liệu trước mọi bước học từ dữ liệu; (2) không để thông tin từ test rò rỉ vào; (3) luôn có baseline; (4) chọn metric phù hợp với loại bài toán; (5) không gán nhãn tùy tiện.

---

## 2. Quy trình chính thức: 9 giai đoạn

### Giai đoạn 1. Problem Definition (xác định bài toán)

| Mục | Nội dung |
|---|---|
| **Mục đích** | Xác định chính xác bài toán, đầu vào/đầu ra, thước đo thành công, ràng buộc |
| **Đầu vào** | Yêu cầu đề tài; tài nguyên (laptop Core Ultra 7 155U, GPU Intel tích hợp, 32 GB RAM) |
| **Công việc** | (1) Định nghĩa A = khôi phục ảnh mờ chuyển động; B = phân loại mức mờ. (2) Đặt câu hỏi nghiên cứu. (3) Đặt tiêu chí thành công **trước khi** chạy thí nghiệm |
| **Phương pháp** | Mô hình suy giảm ảnh: y = k ∗ x + n là **xấp xỉ cho mờ đồng nhất**. Ảnh GoPro được tạo bằng **lấy trung bình M khung hình liên tiếp**, nên mờ **không đồng nhất** theo vùng (máy rung và vật chuyển động riêng). Bài toán ngược bị đặt sai (ill-posed): không biết k, k triệt tiêu một số tần số, một ảnh mờ ứng với nhiều ảnh nét |
| **Đầu ra** | Phát biểu bài toán; câu hỏi nghiên cứu; bảng tiêu chí thành công |
| **Tiêu chí kiểm tra** | A: PSNR/SSIM của NAFNet **vượt ảnh mờ** trên cùng tập test, và nêu khoảng cách so với bản công bố. B: Macro-F1 **vượt baseline lớp đông nhất** |
| **Lỗi có thể xảy ra** | Lấy công thức tích chập một nhân mờ làm mô hình duy nhất. Gọi MSE là "độ mờ". Đánh đồng deblurring với denoising |

### Giai đoạn 2. Data Collection (thu thập dữ liệu)

| Mục | Nội dung |
|---|---|
| **Mục đích** | Có dữ liệu cặp mờ–nét đáng tin cậy, đúng bài toán |
| **Đầu vào** | GoPro_Large (Nah, Kim & Lee, CVPR 2017) |
| **Công việc** | (1) Tải và giải nén vào `data/raw/GOPRO_Large`. (2) **Đếm lại thực tế** số chuỗi và số cặp bằng code, không chép từ README. (3) Ghi lại thư mục `blur` (dùng) và `blur_gamma` (không dùng), giải thích lý do |
| **Phương pháp** | `data/scripts/prepare_gopro.py` ghép cặp theo (chuỗi, tên file), kiểm tra tồn tại, ghi `gopro_manifest.csv` |
| **Đầu ra** | Manifest: split, sequence, blur, sharp, blur_gamma |
| **Tiêu chí kiểm tra** | 3.214 cặp = 2.103 train gốc + 1.111 test **[Đã kiểm tra trong manifest]**; mọi cặp cùng kích thước 1280×720; không trùng; không thiếu |
| **Lỗi có thể xảy ra** | Ghép nhầm ảnh nét của khung khác. Dùng lẫn `blur` và `blur_gamma`. Giấy phép dữ liệu không ghi |

### Giai đoạn 3. Exploratory Data Analysis (khảo sát dữ liệu)

**A. Khảo sát ảnh (cho NAFNet)**

| Mục | Nội dung |
|---|---|
| **Mục đích** | Hiểu đặc điểm ảnh và độ khó của dữ liệu trước khi thiết kế huấn luyện |
| **Đầu vào** | Manifest, ảnh mờ và ảnh nét |
| **Công việc** | Số cặp theo split và theo chuỗi; kích thước và định dạng; phân bố PSNR/SSIM ảnh mờ so với ảnh nét (đây chính là baseline); phương sai Laplacian của ảnh mờ và ảnh nét; ảnh mẫu theo mức độ mờ |
| **Phương pháp** | `data/scripts/eda_gopro.py` |
| **Đầu ra** | `data/processed/eda_gopro/*` (CSV, PNG, báo cáo văn bản) |
| **Tiêu chí kiểm tra** | Số liệu tính lại từ ảnh, khớp với manifest. Biểu đồ có trục, đơn vị và nhãn đúng |
| **Lỗi có thể xảy ra** | Dùng phân bố của **tập test** để ra quyết định thiết kế. Tính tương quan điểm ảnh kiểu dữ liệu bảng (vô nghĩa với ảnh) |

**B. Khảo sát đặc trưng (cho Random Forest)**

| Mục | Nội dung |
|---|---|
| **Công việc** | Histogram và boxplot từng đặc trưng **theo lớp**, chỉ trên train. Tương quan Spearman giữa 6 đặc trưng. Kiểm tra NaN và vô cùng |
| **Tiêu chí kiểm tra** | Các đặc trưng có tách được ba lớp không (nhìn boxplot); đặc trưng nào trùng thông tin (tương quan > 0,9) |
| **Lỗi có thể xảy ra** | Khảo sát trên toàn bộ dữ liệu rồi chọn đặc trưng theo kết quả có chứa test |

### Giai đoạn 4. Data Preprocessing (tiền xử lý)

**A. NAFNet: biến đổi ảnh theo từng bước**

| Bước | Dữ liệu trước → sau | Lý do |
|---|---|---|
| Đọc ảnh | file PNG → mảng uint8 H×W×3, **RGB** (Pillow) | Pillow đọc RGB và đọc được đường dẫn tiếng Việt; tránh nhầm BGR của OpenCV |
| Kiểm tra cặp | Hai ảnh phải cùng kích thước, nếu không thì **báo lỗi** | Không resize ảnh nét vì sẽ làm lệch điểm ảnh |
| Cắt mảnh (chỉ train) | 1280×720 → 256×256, **cùng vị trí** trên ảnh mờ và ảnh nét | Vừa bộ nhớ, tăng đa dạng dữ liệu |
| Tăng cường (chỉ train) | Lật ngang, lật dọc, xoay 90°, **cùng phép biến đổi** cho hai ảnh | Cấu hình gốc của NAFNet cho GoPro có bật lật và xoay **[Cần đối chiếu]** |
| Chuẩn hóa | uint8 [0, 255] → float32 [0, 1] (chia 255) | Hằng số cố định, không tính từ dữ liệu, nên không rò rỉ |
| Sang tensor | H×W×3 → 3×H×W, ghép batch N×3×H×W | Định dạng của PyTorch |
| Đệm (khi suy luận) | Đệm phản chiếu để H, W chia hết cho 2^(số tầng encoder) = 16; chạy xong thì cắt về đúng kích thước | Mạng giảm kích thước 4 lần, mỗi lần một nửa |
| Đầu ra | Kẹp về [0, 1] → nhân 255 → uint8 | Để tính chỉ số và lưu ảnh |

**B. Random Forest: xây dựng đặc trưng**

| Bước | Nội dung |
|---|---|
| Ảnh xám | RGB → ảnh xám, chia 255 |
| 6 đặc trưng | Độ sáng trung bình; độ lệch chuẩn độ sáng; log(1 + phương sai Laplacian); log(1 + gradient Sobel trung bình); log(1 + phương sai gradient); tỉ lệ điểm có gradient > 0,1 |
| Không scaling | Cây quyết định không dựa trên khoảng cách |

**Tiêu chí kiểm tra:** ảnh mờ và ảnh nét qua **đúng cùng một** phép cắt và tăng cường (có bài kiểm thử); miền giá trị [0, 1]; thứ tự kênh RGB.

**Lỗi có thể xảy ra:** cắt khác vị trí giữa ảnh mờ và ảnh nét; tăng cường chỉ một ảnh; tính mean/std từ tập test; resize làm lệch cặp; quên kẹp đầu ra trước khi tính PSNR.

### Giai đoạn 5. Data Splitting (chia dữ liệu)

| Mục | Nội dung |
|---|---|
| **Mục đích** | Đánh giá khách quan, không rò rỉ |
| **Đầu vào** | Manifest |
| **Phương pháp** | **Group split theo chuỗi video.** Test = tập test gốc của GoPro (11 chuỗi, 1.111 cặp), giữ nguyên để so sánh được với tài liệu. Validation = 2 chuỗi lấy ngẫu nhiên từ train gốc bằng seed 42 (180 cặp). Train = 20 chuỗi còn lại (1.923 cặp) **[Đã kiểm tra]** |
| **Công việc cho RF** | Dùng **đúng** cách chia trên; tính ngưỡng MSE (phân vị 1/3 và 2/3) **chỉ trên train**, lưu vào checkpoint, áp nguyên lên valid và test |
| **Đầu ra** | Cột `split` trong manifest; ngưỡng lưu trong `.joblib` |
| **Tiêu chí kiểm tra** | Không chuỗi nào xuất hiện ở hai tập (kiểm tra bằng code); valid và test không bao giờ được đưa vào DataLoader huấn luyện |
| **Lỗi có thể xảy ra** | Chia ngẫu nhiên theo ảnh hoặc theo mảnh: các khung liền kề gần như trùng nhau, gây rò rỉ. Đổi tập test để kết quả đẹp hơn. Valid quá nhỏ hoặc lệch về mức mờ nặng (hiện tại 103/180 ảnh Nặng) |

### Giai đoạn 6. Modeling (xây dựng mô hình)

**A. NAFNet**

| Thành phần | Nội dung |
|---|---|
| Kiến trúc tổng thể | U-Net một giai đoạn: `intro` (Conv 3×3, 3 → width) → encoder (các NAFBlock + Conv 2×2 stride 2, gấp đôi kênh) → middle → decoder (Conv 1×1 + PixelShuffle(2), **cộng** với đặc trưng encoder cùng mức) → `ending` (Conv 3×3, width → 3) → **cộng ảnh đầu vào** (residual toàn cục) |
| NAFBlock | Nhánh 1: LayerNorm → Conv 1×1 (C → 2C) → Depthwise Conv 3×3 → SimpleGate (2C → C) → SCA → Conv 1×1 → nhân β → cộng với đầu vào. Nhánh 2 (FFN): LayerNorm → Conv 1×1 (C → 2C) → SimpleGate → Conv 1×1 → nhân γ → cộng |
| SimpleGate | Chia kênh làm hai nửa X₁, X₂; đầu ra X₁ ⊙ X₂. Phép nhân hai biến là phi tuyến, nên mạng không cần ReLU hay GELU |
| SCA | Trung bình toàn ảnh theo kênh → Conv 1×1 → nhân lại vào đặc trưng. Không có Sigmoid như channel attention truyền thống |
| β, γ | Vector theo kênh, khởi tạo bằng 0, nên ban đầu mỗi khối là phép đồng nhất |
| **Cấu hình đúng cho GoPro width 32** | enc `[1, 1, 1, 28]`, middle `1`, dec `[1, 1, 1, 1]` **[Cần đối chiếu file YAML gốc]** |
| **Cấu hình code đang dùng** | enc `[2, 2, 4, 8]`, middle `12`, dec `[2, 2, 2, 2]`. Đây là **cấu hình của SIDD (khử nhiễu)** **[Đã kiểm tra: `scripts/train_nafnet.py` hàm `make_model`]** |
| Tên gọi | Mô hình đã huấn luyện của nhóm **không được** gọi là "NAFNet-GoPro-width32" |

**B. Random Forest**

| Thành phần | Nội dung |
|---|---|
| Mô hình | 300 cây, `max_features = sqrt` (2 trên 6 đặc trưng), tiêu chí Gini, độ sâu không giới hạn, seed 42 |
| Dự đoán | Trung bình `predict_proba` của 300 cây, chọn lớp có xác suất cao nhất. "Độ tin cậy" chưa được hiệu chỉnh (calibrate) |
| Ứng viên so sánh (đề xuất) | Logistic regression (đa lớp, có scaling trong Pipeline), ngưỡng đơn trên phương sai Laplacian, gradient boosting |

### Giai đoạn 7. Training and Evaluation (huấn luyện và đánh giá)

**A. NAFNet**

| Mục | Nội dung |
|---|---|
| Hàm mất mát | Ứng viên: **L1** (MAE: giữ cạnh, ít nhạy ngoại lai); **L2** (MSE: hướng tới trung bình, dễ làm nhòe); **Charbonnier** (L1 mượt, khả vi tại 0); **PSNR loss** (bản gốc NAFNet dùng cho GoPro **[Cần đối chiếu]**); SSIM loss; perceptual loss (cần VGG, tăng chi phí, giảm PSNR). **Chọn một loss**, ghi lý do; không cộng nhiều loss chỉ cho phức tạp |
| Bộ tối ưu | AdamW. Ghi rõ lr, betas, weight decay. PyTorch mặc định weight decay 0,01, phải ghi rõ là chọn có chủ đích hay chỉ để mặc định |
| Lịch learning rate | **Một** lịch cosine định trước cho toàn bộ quá trình huấn luyện. Không chọn lại lr bằng tay sau khi xem kết quả |
| Gradient clipping | Chuẩn L2 toàn cục; ghi giá trị và lý do |
| Validation | Mỗi epoch, trên ảnh đầy đủ; ghi L1 valid, PSNR valid, SSIM valid |
| Chọn checkpoint | PSNR valid cao nhất. **Không dùng test** |
| Checkpoint | Lưu weights **và** trạng thái optimizer, scheduler, epoch, bước, seed, cấu hình. Thiếu những thứ này thì không resume đúng được |
| Test | Chạy **một lần** sau khi đã chốt checkpoint |
| Theo dõi | L1 train, L1 valid, PSNR/SSIM valid, lr, thời gian mỗi epoch, tổng thời gian, số bước bị bỏ qua |

**B. Random Forest**

| Mục | Nội dung |
|---|---|
| Huấn luyện | Fit trên 1.923 ảnh train (641/641/641) |
| Chọn siêu tham số | Cross-validation **theo nhóm chuỗi video** (GroupKFold) trên train, hoặc dùng tập valid. Không dò trên test |
| Đánh giá | Test 1.111 ảnh: Accuracy, Precision/Recall/F1 từng lớp, Macro-F1, ma trận nhầm lẫn |
| Kiểm tra rò rỉ | (1) Đặc trưng chỉ tính từ ảnh mờ. (2) Ngưỡng nhãn chỉ từ train. (3) Không chuỗi nào chung giữa các tập. (4) Ảnh nét chỉ dùng tạo nhãn, không có trong đặc trưng |

### Giai đoạn 8. Result Analysis (phân tích kết quả)

| Mục | Nội dung |
|---|---|
| So sánh baseline | NAFNet so với ảnh mờ và Wiener, cùng 1.111 ảnh test. Mức tăng PSNR kèm **khoảng tin cậy bootstrap 95%** và kiểm định cặp (Wilcoxon) trên từng ảnh |
| Theo nhóm | PSNR theo từng chuỗi video và theo mức mờ; tỉ lệ ảnh bị xấu đi so với ảnh mờ |
| Ví dụ | Chọn ảnh theo **phân vị** của mức tăng PSNR (tốt nhất, trung vị, kém nhất), không chọn ảnh đẹp. Mỗi mẫu hiển thị: ảnh mờ, ảnh nét, đầu ra NAFNet, PSNR, SSIM |
| Random Forest | Ma trận nhầm lẫn; lớp nào nhầm và nhầm sang đâu; độ quan trọng đặc trưng bằng permutation importance (trả lời CH3) |
| Biểu đồ | Mỗi biểu đồ ghi nguồn số liệu (file CSV). Trục y của biểu đồ cột bắt đầu từ 0, hoặc ghi rõ khi không bắt đầu từ 0. **Không** đặt PSNR và Accuracy chung một biểu đồ |
| Khả năng tổng quát hóa | Thử trên ảnh ngoài GoPro (RealBlur, ảnh điện thoại); ghi định tính nếu không có ảnh nét |

### Giai đoạn 9. Deployment and Conclusion (triển khai và kết luận)

| Mục | Nội dung |
|---|---|
| Triển khai | Ứng dụng Streamlit: tải ảnh → khử mờ → mức mờ → PSNR/SSIM nếu có ảnh nét. Cần: giới hạn kích thước ảnh hoặc chia ảnh thành mảnh (tiling), xử lý xoay EXIF, chọn weights và cấu hình kiến trúc tương ứng |
| Tái lập | Seed, manifest, phiên bản thư viện được ghim, commit, cấu hình từng lần chạy |
| Kết luận | Trả lời từng câu hỏi nghiên cứu bằng số liệu; ghi rõ phạm vi (ảnh GoPro, mờ tổng hợp từ khung hình) |
| Tiêu chí kiểm tra | Mọi con số trong tiểu luận, slide và báo cáo HTML đều truy được về một file kết quả |

---

## 3. Quy trình thực nghiệm (C)

| Hạng mục | Cách làm cho đề tài |
|---|---|
| **Baseline** | A: ảnh mờ (25,64 dB / 0,7795), Wiener (21,66 dB / 0,641) **[Đã kiểm tra trong `results/`]**. Thêm: **weights NAFNet chính thức** chạy qua cùng pipeline. Nếu ra gần số công bố thì pipeline đánh giá đúng. B: lớp đông nhất (Macro-F1 ≈ 0,18), logistic regression, ngưỡng Laplacian |
| **Chọn siêu tham số** | Định trước một lưới nhỏ (lr, loss, độ dài lịch cosine), chọn trên valid. Ghi mọi lần chạy, kể cả lần thất bại |
| **Learning curves** | L1 train và L1 valid trên **cùng một trục**; PSNR valid trên trục riêng. Không dùng hai trục y trên một biểu đồ. Đánh dấu ranh giới giữa các lần chạy nếu huấn luyện tiếp |
| **Overfitting / underfitting** | L1 train và L1 valid cùng còn giảm đều → **underfitting** (chưa train đủ). Train giảm, valid tăng → overfitting. Kết quả hiện tại (+1,51 dB so với ảnh mờ, khoảng 5,7 dB dưới bản công bố) phù hợp với **underfitting do thiếu lượng huấn luyện và sai cấu hình** **[Có khả năng cao]** |
| **Tổng quát hóa** | Test GoPro (cùng miền); RealBlur hoặc ảnh điện thoại (khác miền) |
| **Nhiều seed** | Ít nhất 3 seed cho Random Forest (rẻ). NAFNet thì ghi rõ chỉ chạy được 1 seed vì tài nguyên |
| **Ablation (nếu đủ điều kiện)** | Chỉ làm khi có thời gian: có/không tăng cường; L1 so với PSNR loss; cấu hình SIDD so với GoPro **với cùng ngân sách huấn luyện**. Cho Random Forest: bỏ từng đặc trưng |

---

## 4. Những điểm khác biệt giữa quy trình xử lý ảnh và quy trình đặc trưng

| Khía cạnh | NAFNet (ảnh) | Random Forest (đặc trưng) |
|---|---|---|
| Đơn vị dữ liệu | Cặp ảnh 1280×720×3 | Một dòng 6 số |
| "Feature engineering" | Mạng tự học | Thiết kế thủ công |
| Chuẩn hóa | /255 cố định | Không cần |
| Outlier | Không áp dụng IQR lên điểm ảnh | Có thể kiểm tra, không bắt buộc |
| Tăng cường dữ liệu | Lật/xoay hình học, áp cho cả cặp | Không áp dụng |
| Mất cân bằng | Theo độ khó; không dùng SMOTE | Theo lớp; báo cáo Macro-F1 |
| Chia dữ liệu | Theo chuỗi video | Dùng lại đúng cách chia của nhánh A |
| Chỉ số | PSNR, SSIM | Accuracy, Precision, Recall, F1 |

---

## 5. Đối chiếu với code hiện tại và các thay đổi đề xuất

Mức độ: **Cao** = làm sai kết quả hoặc sai tên mô hình · **TB** = thiếu so với quy trình · **Thấp** = cải thiện chất lượng.
**Chưa thay đổi nào được thực hiện.**

| Mã | Giai đoạn | Thành phần (file) | Hiện trạng **[Đã kiểm tra]** | Khoảng cách với quy trình | Thay đổi đề xuất | Lý do | Mức |
|---|---|---|---|---|---|---|---|
| M1 | 6 | `scripts/train_nafnet.py` `make_model` | Cứng cấu hình `[2,2,4,8]` / 12 / `[2,2,2,2]` | Đây là cấu hình SIDD, không phải GoPro | Thêm tham số `--arch {gopro, sidd}`; mặc định giữ `sidd` để weights cũ vẫn chạy | Đúng bài toán; nạp được weights chính thức; vẫn tái lập được kết quả cũ | **Cao** |
| M2 | 6, 9 | Tên file `weights/NAFNet-GoPro-width32.pth` | Trùng tên mô hình chính thức | Gây hiểu nhầm | Đổi tên thành kiểu `nafnet-sidd-arch-w32-run7-ep23.pth` khi xuất bản; cập nhật đường dẫn mặc định | Trung thực về nguồn gốc mô hình | **Cao** |
| M3 | 8, C | Đánh giá với weights chính thức | Chưa có | Thiếu mốc kiểm chứng pipeline | Thêm `--arch` vào `scripts/evaluate_deblurring.py`; chạy weights chính thức trên test | Phân biệt lỗi do huấn luyện hay do pipeline | **Cao** |
| M4 | 4 | `scripts/gopro_dataset.py` | Chỉ cắt ngẫu nhiên; không lật, không xoay | Thiếu tăng cường so với cấu hình gốc | Thêm lật ngang/dọc và xoay 90° **cùng phép** cho cặp, chỉ ở train; có bài kiểm thử | Tăng đa dạng dữ liệu, đúng chuẩn | TB |
| M5 | 7 | Checkpoint (`train_nafnet.py`, khối `torch.save`) | Chỉ lưu `params`, `epoch`, `valid_l1`, `valid_psnr` | Không lưu optimizer, scheduler, bước, cấu hình, nên `--init-weights` thực chất là **khởi động lại**, không phải resume | Lưu đầy đủ trạng thái; thêm `--resume` riêng với `--init-weights` | Huấn luyện tiếp đúng nghĩa; giải thích được 6 lần chạy | TB |
| M6 | 7 | Lịch lr | Mỗi lần chạy một lịch cosine mới, lr chọn tay | Không có lịch định trước | Một lịch cosine theo tổng số bước, cấu hình trong file config | Tránh mò mẫm, tái lập được | TB |
| M7 | 7 | Bộ tối ưu | `AdamW(lr)`: betas và weight decay để mặc định PyTorch | Không ghi lý do | Đưa betas và weight decay vào tham số, ghi giá trị trong lịch sử chạy | Mỗi siêu tham số phải có lý do | Thấp |
| M8 | 7 | Hàm mất mát | `l1_loss` | Hợp lệ, nhưng chưa so với PSNR loss của bản gốc | Giữ L1, hoặc thêm tùy chọn PSNR loss nếu làm ablation | Có lựa chọn và lý do rõ ràng | Thấp |
| M9 | 7 | Theo dõi huấn luyện | Ghi L1 train, L1 valid, PSNR valid, lr | Thiếu SSIM valid; không lưu cấu hình mỗi lần chạy | Thêm SSIM valid (mỗi vài epoch) và file cấu hình JSON cạnh lịch sử | Đủ dữ liệu cho learning curves | Thấp |
| M10 | 8 | `scripts/visualize.py` / biểu đồ | Biểu đồ PSNR trục y tự co giãn; lịch sử ghép nhiều lần chạy | Có thể gây hiểu nhầm | Trục y bắt đầu từ 0, hoặc ghi rõ; đánh dấu ranh giới lần chạy; mỗi biểu đồ ghi nguồn CSV | Biểu đồ phản ánh đúng dữ liệu | **Cao** |
| M11 | 8 | Phân tích thống kê | Không có | Thiếu khoảng tin cậy, kiểm định, phân tích theo chuỗi | Script mới đọc `results/gopro_test_metrics.csv` và `gopro_test_input_baseline.csv`: bootstrap CI, Wilcoxon, PSNR theo chuỗi, tỉ lệ ảnh xấu đi, chọn mẫu theo phân vị | Không cần train lại; dùng dữ liệu đã có | TB |
| M12 | 6, 7 | `scripts/train_blur_classifier.py` | Chỉ Random Forest, tham số cố định | Thiếu baseline và so sánh mô hình | Thêm baseline lớp đông nhất, logistic regression, ngưỡng Laplacian; GroupKFold theo chuỗi; 3 seed | Đúng mục 10–11 của bài giảng | TB |
| M13 | 8 | CH3: độ quan trọng đặc trưng | Chưa có | Câu hỏi nghiên cứu bỏ ngỏ | Permutation importance trên test | Trả lời CH3 | TB |
| M14 | 3, 6 | Nhãn proxy MSE | Có, nhưng mô tả là "mức độ mờ" | Nhãn không phải độ mờ cảm nhận | Đổi tên thành "mức sai lệch so với ảnh nét (proxy)" trong tài liệu; nếu có thể, kiểm chứng trên khoảng 50 ảnh bằng đánh giá của người | Đúng mục 3 của bài giảng: không gán nhãn tùy tiện | **Cao** (về diễn giải) |
| M15 | 3 | `data/scripts/eda_gopro.py` | Tính thống kê cho cả train, valid, test | Thống kê test chỉ nên dùng để mô tả, không dùng để ra quyết định | Ghi rõ trong báo cáo EDA: quyết định thiết kế chỉ dựa trên train | Đúng nguyên tắc chống rò rỉ | Thấp |
| M16 | 7 | `scripts/evaluate_deblurring.py` `_fallback_structural_similarity` | Không phải SSIM thật | Nếu thiếu scikit-image sẽ ra số sai | Bỏ fallback, báo lỗi khi thiếu thư viện | Chỉ số phải đúng định nghĩa | TB |
| M17 | 4 | Đệm khi suy luận | Ngoài mô hình đệm phản chiếu đến bội số 8; trong mô hình đệm số 0 đến bội số 16 | Không nhất quán (ảnh 1280×720 không bị ảnh hưởng) | Đệm phản chiếu đến `model.padder_size` (16) | Nhất quán, không tạo biên giả | Thấp |
| M18 | 9 | `src/report.py`, `project_design.md` | Ghi chọn checkpoint theo L1, lr 0,001, batch 1, 50 epoch | Sai so với thực tế | Sửa theo các mục A1–A7 đã liệt kê trước đó | Tài liệu khớp với code | **Cao** |
| M19 | 9 | `requirements.txt` | `torch>=2.1`, không ghim phiên bản | Khó tái lập | Ghim phiên bản đã dùng; ghi riêng môi trường XPU | Tái lập | Thấp |
| M20 | 9 | `app_test/app.py` | Không giới hạn kích thước, không xử lý EXIF | Ảnh lớn có thể tràn RAM | Thu nhỏ hoặc chia mảnh; `ImageOps.exif_transpose`; chọn weights và kiến trúc | Triển khai an toàn | Thấp |

### Thứ tự thực hiện đề xuất

1. **Không cần train lại:** M10, M11, M13, M14, M16, M18. Sửa biểu đồ, thống kê, diễn giải, tài liệu.
2. **Kiểm chứng pipeline:** M1, M2, M3. Chạy weights chính thức cho GoPro.
3. **Sửa quy trình huấn luyện cho lần sau:** M4–M9. Có thể kết hợp fine-tune từ weights chính thức, vì train lại từ đầu với lượng huấn luyện của bản gốc không khả thi trên GPU tích hợp.
4. **Bổ sung Random Forest:** M12.
5. **Hoàn thiện:** M15, M17, M19, M20.

---

## 6. Những điều chưa xác minh

- Cấu hình YAML gốc của NAFNet cho GoPro width 32: kiến trúc, loss, betas, weight decay, grad clip, số vòng lặp. Cần mở file `options/train/GoPro/NAFNet-width32.yml` trong repository gốc để xác nhận từng dòng **[Cần đối chiếu]**.
- Weights chính thức có nạp được vào `NAFNetarch.py` ở chế độ `strict=True` hay không: tên lớp trùng với bản gốc, nhưng phải chạy mới chắc **[Chưa xác minh]**.
- PSNR của weights chính thức trên pipeline của nhóm **[Chưa xác minh]**.
- Thời gian huấn luyện lại hoặc fine-tune trên laptop **[Chưa xác minh]**.
