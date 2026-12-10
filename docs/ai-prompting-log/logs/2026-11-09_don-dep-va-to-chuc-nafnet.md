# Dọn dẹp dự án và đưa NAFNet vào package algorithms

> **Mục log tái dựng.** Viết lại sau khi thực hiện, dựa trên lịch sử Git (commit có `Co-authored-by: Copilot`). Prompt là diễn đạt lại theo ý, **không phải nguyên văn**.

- **Ngày:** 2026-11-09
- **Người thực hiện:** Trương Thành Công
- **Công cụ AI:** GitHub Copilot
- **Hạng mục:** NAFNet / Cấu trúc mã
- **Loại log:** Tái dựng

## 1. Mục tiêu

Sau khi gộp nhiều nhánh của các thành viên, mã bị trùng lặp và đặt lộn xộn. Cần thống nhất thư mục `models/algorithms/`.

## 2. Prompt

```text
Sau khi merge, repo có nhiều file trùng và file không dùng. Hãy liệt kê file lỗi thời,
và di chuyển NAFNet vào models/algorithms/ cùng các thuật toán khác, sửa lại các import.
```

## 3. Phản hồi của AI (tóm tắt)

- Đề xuất xoá file trùng, chuyển `nafnet.py` vào `models/algorithms/`.
- Cập nhật import và `__init__.py`.

## 4. Kết quả áp dụng

- Commit: `e983760`, `0060d35`, `9b61c74`

## 5. Kiểm chứng

- [x] Import thử các module sau khi di chuyển

## 6. Nhận xét

AI xử lý tốt việc sửa import hàng loạt; vẫn phải kiểm tra lại các xung đột merge bằng tay.
