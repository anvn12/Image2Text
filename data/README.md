# 1.5. Data — Đường link dữ liệu, mô tả mẫu & tập ảnh kết quả

Thư mục `data/` gồm 2 thư mục con:
- **`samples/`**: 1 ảnh gốc + 1 file `.json` nhãn nguyên bản tiếng Anh cho từng tập dữ liệu chuẩn.
- **`results/`**: tập ảnh kết quả chạy thực nghiệm 3 mô hình (**BLIP-2**, **LLaVA-1.5**, **LaDiC**) trên GPU A100.

**Google Drive nhóm:** <https://drive.google.com/drive/folders/1FI6e6gtvgkK_I4WLsKljkBhA1ir6_hpI?usp=sharing>

---

## 1. Đường link 8 tập dữ liệu chuẩn

### Nhóm dữ liệu huấn luyện (Training)

| # | Tập dữ liệu | Dùng cho mô hình | File mẫu (`samples/`) | Đường link dữ liệu |
|---|---|---|---|---|
| 1 | **Visual Genome** | BLIP-2 (Stage 1–2), LLaVA-1.5 (Stage 2) | `visual_genome.jpg` · `.json` | [Trang chủ](http://visualgenome.org/) · [Xem trên HF](https://huggingface.co/datasets/ljnlonoljpiljm/visual_genome) |
| 2 | **Conceptual Captions (CC3M / CC12M)** | BLIP-2 (Stage 1–2), LLaVA v1.0 (Stage 1: CC-595K) | `conceptual_captions.jpg` · `.json` | [GitHub gốc](https://github.com/google-research-datasets/conceptual-captions) · [Xem trên HF](https://huggingface.co/datasets/pixparse/cc3m-wds) |
| 3 | **LAION (LAION-400M / LCS-558K)** | BLIP-2 (Stage 1–2: 115M ảnh), LLaVA-1.5 (Stage 1: LCS-558K) | `laion.jpg` · `.json` | [Trang gốc LAION](https://laion.ai/blog/laion-400-open-dataset/) · [LCS-558K trên HF](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain) |
| 4 | **LLaVA-Instruct (158K / 150K)** | LLaVA / LLaVA-1.5 (Stage 2) | `llava_instruct.jpg` · `.json` | [Hugging Face (gốc)](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) |
| 5 | **TextCaps** | LLaVA-1.5 (Stage 2: 22K mẫu) | `textcaps.jpg` · `.json` | [Trang chủ](https://textvqa.org/textcaps/) · [Xem trên HF](https://huggingface.co/datasets/lmms-lab-encoder/TextCaps) |

### Nhóm dữ liệu đánh giá (Evaluation)

| # | Tập dữ liệu | Dùng cho mô hình | File mẫu (`samples/`) | Đường link dữ liệu |
|---|---|---|---|---|
| 6 | **MS-COCO (Karpathy / Val2017)** | Eval: BLIP-2, LLaVA-1.5, LaDiC; Train/FT: BLIP-2 (Stage 1–3), LaDiC | `ms_coco.jpg` · `.json` | [Trang chủ](https://cocodataset.org/) · [Xem trên HF](https://huggingface.co/datasets/lmms-lab-encoder/COCO-Caption2017) |
| 7 | **NoCaps** | BLIP-2 (chỉ đánh giá zero-shot, KHÔNG train) | `nocaps.jpg` · `.json` | [Trang chủ](https://nocaps.org/) · [Xem trên HF](https://huggingface.co/datasets/HuggingFaceM4/NoCaps) |
| 8 | **LLaVA-Bench (In-the-Wild & COCO)** | LLaVA / LLaVA-1.5 (đánh giá) | `llava_bench.jpg` · `.json` | [Hugging Face (gốc)](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild) |

---

## 2. Mô tả cấu trúc dữ liệu

### 2.1. Dạng Ảnh và câu chú thích ngắn (đại diện: MS-COCO)

Đây là dạng dữ liệu cơ bản dùng cho BLIP-2 (không phải BLIP gốc) và LaDiC. Mỗi mẫu gồm một bức ảnh kèm một hoặc nhiều câu mô tả ngắn khoảng 10 từ, trình bày khách quan nội dung chính trong ảnh.

<img src="samples/ms_coco.jpg" width="260"/>

```json
{
  "image_id": 39769,
  "captions": [
    "A couple of cats laying on top of a pink blanket.",
    "There are two cats laying down with two remotes",
    "Two cats sleeping with a remote control near each of them.",
    "two cats lying near two remotes on a purple sheets",
    "Two cats asleep on a sofa with a blanket on it."
  ]
}
```

Các tập dữ liệu có cấu trúc tương tự MS-COCO:
- **Conceptual Captions (CC3M, CC12M) và LAION-400M:** cùng cấu trúc gồm một ảnh và một câu mô tả ngắn, nhưng nhãn được thu tự động từ văn bản thay thế trên web nên còn nhiều nhiễu. Trước khi tiền huấn luyện BLIP-2, các câu mô tả web này được lọc và tạo lại bằng cơ chế CapFilt để giữ hai câu sát nội dung ảnh nhất.
- **NoCaps:** cấu trúc tương tự MS-COCO nhưng mỗi ảnh có tới 10 câu chú thích do người viết và chứa nhiều đối tượng mới không xuất hiện trong MS-COCO, dùng riêng để đánh giá khả năng tổng quát hóa của BLIP-2.
- **TextCaps:** cấu trúc tương tự MS-COCO với 5 câu mỗi ảnh, nhưng người viết bắt buộc phải đọc và đưa các chữ xuất hiện trong ảnh vào câu mô tả.
- **LaDiC:** huấn luyện và đánh giá trực tiếp trên chính MS-COCO (giới hạn độ dài 24 từ), không cần tiền huấn luyện trên kho dữ liệu web lớn.

### 2.2. Dạng Ảnh kèm khung bao và mô tả từng vùng (đại diện: Visual Genome)

Khác với MS-COCO chỉ mô tả toàn cảnh bằng một câu, mỗi ảnh trong Visual Genome được gắn nhiều tọa độ khung bao cho từng vật thể, kèm thuộc tính và cụm câu mô tả riêng cho từng vùng ảnh. Tập này được dùng cùng nhóm nhãn sạch khi tiền huấn luyện BLIP-2 và bổ sung hiểu biết cục bộ cho LLaVA-1.5.

<img src="samples/visual_genome.jpg" width="260"/>

```json
{
  "image_id": 1,
  "region_phrases": [
    {"bbox": [0.53, 0.10, 0.63, 0.33], "phrase": "the clock is green in colour"},
    {"bbox": [0.24, 0.62, 0.47, 0.80], "phrase": "shade is along the street"}
  ],
  "objects": [
    {"labels": ["clock"], "attributes": ["green", "tall"], "bbox": [0.53, 0.15, 0.62, 0.72]}
  ]
}
```

### 2.3. Dạng Hội thoại theo chỉ dẫn của LLaVA và LLaVA-1.5

Dữ liệu của LLaVA khác hẳn hai dạng trên vì không chỉ có cặp ảnh và câu chú thích cố định, mà được tổ chức thành từng mẫu hội thoại gồm ba phần: bức ảnh, câu lệnh yêu cầu của người dùng và câu trả lời mục tiêu của trợ lý. Khi huấn luyện, mô hình chỉ học dự đoán phần câu trả lời (không tính lỗi trên ảnh và câu hỏi), nhờ đó biết điều chỉnh độ dài và mức độ chi tiết theo đúng yêu cầu đầu vào.

- **Giai đoạn 1 (căn chỉnh đặc trưng):** dùng các cặp ảnh và chú thích ngắn từ Conceptual Captions hoặc tập con LAION–CC–SBU, đóng gói thành hội thoại một lượt gồm câu yêu cầu mô tả ngắn và câu chú thích gốc.
- **Giai đoạn 2 (tinh chỉnh theo chỉ dẫn):** do chưa có sẵn tập mô tả chi tiết do người viết, nhóm tác giả đưa 5 câu chú thích cùng tọa độ vật thể của MS-COCO cho GPT-4 sinh ra 158 nghìn mẫu gồm mô tả chi tiết nhiều câu, hội thoại và suy luận phức tạp (khi huấn luyện mạng chỉ nhận ảnh MS-COCO gốc sạch, không vẽ khung bao). Ở bản LLaVA-1.5, dữ liệu được trộn thêm TextCaps và Visual Genome kèm câu lệnh quy định rõ độ dài đầu ra.

<img src="samples/llava_instruct.jpg" width="200"/>

```json
{
  "sample_id": "000000442786",
  "conversations": [
    {
      "from": "human",
      "value": "What do you see happening in this image?\n<image>"
    },
    {
      "from": "gpt",
      "value": "The scene depicts a lively plaza area with several people walking and enjoying their time. A man is standing in the plaza with his legs crossed, holding a kite in his hand...\n\nNumerous people are scattered throughout the plaza, walking and interacting with others..."
    }
  ]
}
```

Tập có cấu trúc tương tự LLaVA-Instruct là **LLaVA-Bench**, cũng gồm ảnh, câu hỏi và đáp án tham chiếu chi tiết của GPT-4, nhưng dùng để đánh giá khả năng mô tả chi tiết, suy luận ngữ cảnh và phát hiện lỗi ảo giác.

---

## 3. Tập ảnh kết quả (`results/`)

![So sánh kết quả LaDiC, BLIP-2 và LLaVA-1.5 trên ảnh MS-COCO 000000039769](results/result_comparison_000000039769.png)

- Kết quả chạy đồng bộ qua `captioning.ModelPool` trên NVIDIA A100-SXM4-40GB (`bfloat16`, đã `warm_up`) cho ảnh `samples/ms_coco.jpg`; số liệu chi tiết lưu tại `results/demo_a100.json`.
