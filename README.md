# Image2Text

XLAV project: khảo sát sinh câu chú thích từ ảnh (Đồ án 2.4) với BLIP-2, LLaVA và Diffusion.

- Google Drive: <https://drive.google.com/drive/folders/1FI6e6gtvgkK_I4WLsKljkBhA1ir6_hpI?usp=sharing>
- LaTeX (Overleaf): <https://www.overleaf.com/project/6b0c47afe254b44220250746/share#e56dd6c0efd2ee752b3d7dead56660593e651757b8f587be>

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `report/` | Báo cáo LaTeX (`main.tex`, `main.pdf`) |
| `src/captioning/` | Package dùng chung: nạp và chạy LaDiC, BLIP-2, LLaVA-1.5 |
| `app/` | App Gradio so sánh ba model |
| `experiments/` | Script thực nghiệm được báo cáo trích dẫn, kết quả ở `results/` |
| `data/` | Mục 1.5 Data: tập dữ liệu mẫu (ảnh + nhãn gốc), đường link dữ liệu và ảnh kết quả |
| `notebooks/` | Notebook chạy trên Colab hoặc Kaggle |
| `papers/` | Các paper tham khảo |
| `docs/` | Hướng dẫn, tiêu chí của giảng viên và kế hoạch viết báo cáo |

## Chạy

**Trên Colab:** mở `notebooks/app.ipynb`, chọn runtime A100 và làm theo hướng dẫn trong notebook.

**Trên máy có GPU NVIDIA:**

```bash
pip install -e .
python app/gradio_app.py
python experiments/demo_captioning.py --image path/to/sample.jpg
```

Nạp cả ba model cần khoảng 25 GB VRAM. GPU nhỏ hơn thì chạy từng model bằng `--models`.

Máy không có GPU vẫn chạy được riêng LaDiC: thêm `--models ladic` vào một trong hai lệnh trên.

## Đánh giá

Script mẫu tính độ dài, BLEU-4, METEOR, CIDEr, CLIP-S, RefCLIP-S và PAC-S++ cho LaDiC, BLIP-2, LLaVA-1.5 và câu của người, trên 20 ảnh COCO Karpathy test:

```bash
pip install -e ".[eval]"     # cần thêm Java
python experiments/evaluate.py
python experiments/evaluate.py --configs human ladic-5 ladic-30     # không cần GPU
```

Trên Colab thì dùng `notebooks/evaluate.ipynb`. Không có BRIDGE vì tác giả chưa công bố code và trọng số. Số trong báo cáo trích từ paper, không lấy từ script này.

`notebooks/smoke_test.ipynb` là bản chạy thử ban đầu, dùng code gốc của LaDiC. Kết quả của nó là `experiments/results/smoke_test.json`.
