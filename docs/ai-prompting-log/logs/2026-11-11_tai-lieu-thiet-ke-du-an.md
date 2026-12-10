# Viết README, tài liệu thiết kế và thí nghiệm Wiener Filter

> **Mục log tái dựng.** Viết lại sau khi thực hiện, dựa trên lịch sử Git (commit có `Co-authored-by: Copilot`). Prompt là diễn đạt lại theo ý, **không phải nguyên văn**.

- **Ngày:** 2026-11-11
- **Người thực hiện:** Trương Thành Công
- **Công cụ AI:** GitHub Copilot
- **Hạng mục:** Tài liệu
- **Loại log:** Tái dựng

## 1. Mục tiêu

Hoàn thiện tài liệu: hướng dẫn sử dụng, thiết kế hệ thống và ghi lại thí nghiệm Wiener Filter.

## 2. Prompt

```text
Viết lại README.md bằng tiếng Việt: giới thiệu, dữ liệu, cấu trúc thư mục,
cài đặt, huấn luyện, đánh giá, báo cáo, kiểm thử. Lệnh dùng cú pháp PowerShell.
```

```text
Viết docs/description/project_design.md mô tả thiết kế hệ thống khử mờ:
luồng dữ liệu, các module, đầu vào/đầu ra, chỉ số đánh giá.
```

```text
Bổ sung phần thí nghiệm vào tài liệu Wiener Filter: thiết lập, kết quả PSNR/SSIM, nhận xét hạn chế.
```

## 3. Phản hồi của AI (tóm tắt)

- Sinh README theo cấu trúc mục đánh số.
- Sinh `project_design.md` (~210 dòng) và phần thí nghiệm Wiener (~50 dòng).

## 4. Kết quả áp dụng

- Commit: `cbd2105`, `9fd6fe3`, `2bab332`

## 5. Kiểm chứng

- [x] Đối chiếu số liệu trong tài liệu với file CSV kết quả
- [x] Chạy thử các lệnh trong README

## 6. Nhận xét

AI có xu hướng viết chung chung; cần đưa số liệu thật vào prompt hoặc kiểm tra lại sau.
