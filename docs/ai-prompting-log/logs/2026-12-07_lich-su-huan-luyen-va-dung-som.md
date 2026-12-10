# Lưu lịch sử huấn luyện, dừng sớm và học tiếp từ checkpoint cho NAFNet

- **Ngày:** 2026-12-07
- **Người thực hiện:** <tên thành viên>
- **Công cụ AI:** Claude (Claude Opus 5.5), ứng dụng Claude
- **Hạng mục:** NAFNet
- **Loại log:** Nguyên văn

## 1. Mục tiêu

Sau lần huấn luyện thứ hai (10 epoch, valid PSNR 24,42 dB, ảnh mờ 23,92 dB), mô hình vẫn đang cải thiện nhưng chưa rõ cần huấn luyện bao nhiêu là đủ. Cần một cách để theo dõi đường học và biết khi nào nên dừng.

## 2. Prompt

```text
vậy cần bao nhiêu là đủ
```

```text
làm sao để biết bao nhiêu là đủ
```

Prompt tiếp theo (sau khi AI đề xuất ghi lịch sử, tự dừng và học tiếp từ checkpoint):

```text
được thêm đi
```

## 3. Phản hồi của AI (tóm tắt)

- Không có số epoch cố định là "đủ"; cần theo dõi đường học (learning curve) của `valid_psnr`: còn đi lên thì học tiếp, đi ngang thì dừng, đi xuống trong khi `train_l1` vẫn giảm là overfitting.
- Đề xuất quy tắc dừng sớm: dừng khi `valid_psnr` không tăng quá 0,05 dB trong 5 epoch liên tiếp.
- So với cấu hình tham chiếu của NAFNet trên GoPro (8 GPU × batch 8, 400 nghìn bước), lần huấn luyện 2 mới bằng khoảng 0,08% số lượt ảnh.
- Lưu ý tập validation chỉ có 2 sequence và lệch về mờ nặng, nên đường `valid_psnr` có thể dao động.
- Thêm vào `scripts/train_nafnet.py`:
  - `--init-weights`: học tiếp từ checkpoint; `valid_psnr` của checkpoint trở thành mức phải vượt.
  - `--patience`, `--min-delta`: tự dừng sớm (mặc định tắt, `--min-delta 0.05`).
  - `--history`: ghi mỗi epoch vào `results/nafnet_training_history.csv` và vẽ lại `results/nafnet_training_history.png`.
  - Checkpoint tốt nhất được chọn theo `valid_psnr` thay vì `valid_l1`.

## 4. Kết quả áp dụng

- File thay đổi: `scripts/train_nafnet.py`
- Commit: <chưa commit>
- Lệnh đề xuất:

```powershell
Copy-Item weights\NAFNet-GoPro-width32.pth weights\NAFNet-run2-ep10.pth
python scripts\train_nafnet.py --init-weights weights\NAFNet-run2-ep10.pth --epochs 30 --learning-rate 1e-4 --patience 5 --device xpu --num-workers 2 --batch-size 4
```

## 5. Kiểm chứng

- [ ] Đã chạy `python -m pytest -q`
- [ ] Đã chạy thử huấn luyện với `--init-weights` và `--patience`
- [x] Đã đọc lại và hiểu mã do AI tạo

Ghi chú kiểm chứng: AI đã kiểm tra cú pháp và chạy thử hàm ghi CSV và vẽ đồ thị với dữ liệu giả; phần dùng PyTorch (nạp checkpoint, dừng sớm) chưa được chạy thử.

## 6. Nhận xét

Hỏi "bao nhiêu là đủ" không có đáp án số cố định; câu hỏi đúng là "làm sao để biết", và câu trả lời là ghi lại đường học rồi đặt quy tắc dừng.
