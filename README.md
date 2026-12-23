# Image2Text

XLAV project: khảo sát sinh câu chú thích từ ảnh (Đồ án 2.4) với BLIP-2, LLaVA và Diffusion.

- Google Drive: <https://drive.google.com/drive/folders/1FI6e6gtvgkK_I4WLsKljkBhA1ir6_hpI?usp=sharing>
- LaTeX (Overleaf): <https://www.overleaf.com/project/6b0c47afe254b44220250746/share#e56dd6c0efd2ee752b3d7dead56660593e651757b8f587be>

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `report/` | Báo cáo LaTeX (`main.tex`, `main.pdf`) |
| `experiments/` | Script thực nghiệm được báo cáo trích dẫn |
| `notebooks/` | Notebook chạy trên Colab hoặc Kaggle |
| `papers/` | Các paper tham khảo |
| `docs/` | Hướng dẫn, tiêu chí của giảng viên và kế hoạch viết báo cáo |

## Chạy thử

Cần GPU NVIDIA (Colab hoặc Kaggle). Mở `notebooks/smoke_test.ipynb` để chạy LaDiC, BLIP-2 và LLaVA-1.5 trên cùng một ảnh.

Hoặc chạy script chỉ gồm BLIP-2 và LLaVA-1.5:

```bash
pip install torch transformers accelerate bitsandbytes pillow
python experiments/demo_captioning.py --image path/to/sample.jpg --load-4bit
```
