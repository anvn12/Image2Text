# Image2Text

Đồ án môn học 2.4: khảo sát image captioning với BLIP-2, LLaVA và Diffusion. Báo cáo và tài liệu viết bằng tiếng Việt, giữ thuật ngữ gốc tiếng Anh.

## Môi trường

- GPU của nhóm: Colab A100 và Kaggle miễn phí.
- Model chỉ chạy trên GPU của Colab hoặc Kaggle. Trên máy không có CUDA chỉ chạy LaDiC (`--models ladic`); BLIP-2 và LLaVA cần 16-28 GB RAM ở float32.
- Lệnh chạy nằm trong `README.md`.

## Code

- App, script và notebook đều gọi model qua `captioning.ModelPool`. Không viết lại phần nạp model ở nơi khác.
- `src/captioning/ladic.py` viết lại phần suy luận của LaDiC và đã được đối chiếu khớp với code gốc. Text decoder chỉ gồm `lm_head`, khác paper, là cố ý.
- Khi so độ trễ, chạy từng model một và gọi `warm_up` trước. Không trộn độ trễ LaDiC trong `smoke_test.json` (code gốc) với số của bản viết lại.
- `src/captioning/metrics.py` đã được đối chiếu với code gốc của CLIP-S và PAC-S++. PAC-S++ dùng `w=2.5` theo paper, không phải `2.0` trong code của tác giả.
- CIDEr trên mẫu nhỏ chỉ dùng để so các cấu hình trong cùng một lần chạy.

## Tiêu chí chấm

Đọc trước khi sửa báo cáo hoặc thiết kế thực nghiệm:

- `docs/phuong-phap.md`: các bước làm đồ án
- `docs/huong-dan-trinh-bay.md`: nội dung từng chương
- `docs/loi-thuong-gap.md`: góp ý của giảng viên về các lỗi hay mắc

`docs/report-plan.md` là kế hoạch cũ. Đường dẫn `d:/uni-2026/...` trong đó không còn đúng.

## Quy tắc

- Mỗi số liệu ở Chương 4 phải có trích dẫn hoặc file kết quả trong `experiments/results/`.
- Không so trực tiếp số của nhóm với số từ paper khi khác checkpoint, prompt hoặc tập ảnh.
- `report/main.tex` nhắc tới `experiments/demo_captioning.py`. Đổi đường dẫn thì sửa cả hai.
- Build báo cáo trong `report/`: `latexmk -pdf -outdir=build main.tex`. `build/` đã được ignore. Chỉ cập nhật `report/main.pdf` khi muốn phát hành bản báo cáo mới.
