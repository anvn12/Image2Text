# 1.5. Data — Đường link dữ liệu, miền ảnh, cấu trúc huấn luyện & tập ảnh kết quả

Thư mục `data/` gồm 2 thư mục con:
- **`samples/`**: 1 ảnh gốc + 1 file `.json` (trích đúng 1 mẫu đại diện từ tập dữ liệu gốc trên link, giữ nguyên văn nhãn tiếng Anh kèm metadata nguồn) cho từng tập dữ liệu chuẩn.
- **`results/`**: tập ảnh kết quả chạy thực nghiệm 3 mô hình (**BLIP-2**, **LLaVA-1.5**, **LaDiC**) trên GPU A100.

**Google Drive nhóm:** <https://drive.google.com/drive/folders/1FI6e6gtvgkK_I4WLsKljkBhA1ir6_hpI?usp=sharing>

---

## 1. Đường link & miền ảnh của 8 tập dữ liệu chuẩn

### Nhóm dữ liệu huấn luyện (Training)

| # | Tập dữ liệu | Miền ảnh & Chủ đề (Tổng quát hay chuyên biệt) | Dùng cho mô hình | File mẫu (`samples/`) | Đường link dữ liệu |
|---|---|---|---|---|---|
| 1 | **Visual Genome** | **Ảnh đời sống tự nhiên**, cảnh dày đặc nhiều vật thể (giao thoa MS-COCO & YFCC100M); tập trung mô tả chi tiết từng vùng, thuộc tính và quan hệ giữa vật thể (rộng hơn 80 lớp COCO) | BLIP-2 (Stage 1–2), LLaVA-1.5 (Stage 2) | `visual_genome.jpg` · `.json` | [Trang chủ](http://visualgenome.org/) · [Xem trên HF](https://huggingface.co/datasets/ljnlonoljpiljm/visual_genome) |
| 2 | **Conceptual Captions (CC3M / CC12M)** | **Tổng quát, đa thể loại từ web**: đời sống, phong cảnh, kiến trúc, sản phẩm, sự kiện, minh họa... (CC3M thay tên riêng bằng danh từ khái quát) | BLIP-2 (Stage 1–2), LLaVA v1.0 (Stage 1: CC-595K) | `conceptual_captions.jpg` · `.json` | [GitHub gốc](https://github.com/google-research-datasets/conceptual-captions) · [Xem trên HF](https://huggingface.co/datasets/pixparse/cc3m-wds) |
| 3 | **LAION (LAION-400M / LCS-558K)** | **Tổng quát rộng nhất từ Internet**: ảnh chụp, sản phẩm thương mại điện tử (như mẫu đệm `laion.jpg`), poster, tranh vẽ, đồ họa... phủ khái niệm đuôi dài (*long-tail*); LCS-558K lọc cân bằng khái niệm | BLIP-2 (Stage 1–2: 115M ảnh), LLaVA-1.5 (Stage 1: LCS-558K) | `laion.jpg` · `.json` | [Trang gốc LAION](https://laion.ai/blog/laion-400-open-dataset/) · [LCS-558K trên HF](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain) |
| 4 | **LLaVA-Instruct (158K / 150K)** | **Dùng lại ảnh MS-COCO** (miền ảnh đời sống tự nhiên 80 lớp, không thêm miền ảnh mới); chỉ mở rộng dạng nhãn ngôn ngữ (mô tả chi tiết, hội thoại, suy luận do GPT-4 sinh) | LLaVA / LLaVA-1.5 (Stage 2) | `llava_instruct.jpg` · `.json` | [Hugging Face (gốc)](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) |
| 5 | **TextCaps** | **Tập trung chuyên biệt vào ảnh đời thực có chữ viết (scene text)** từ OpenImages: bìa sách, biển hiệu, bao bì sản phẩm, mặt đồng hồ, bảng chỉ dẫn, nhãn chai... | LLaVA-1.5 (Stage 2: 22K mẫu) | `textcaps.jpg` · `.json` | [Trang chủ](https://textvqa.org/textcaps/) · [Xem trên HF](https://huggingface.co/datasets/lmms-lab-encoder/TextCaps) |

### Nhóm dữ liệu đánh giá (Evaluation)

| # | Tập dữ liệu | Miền ảnh & Chủ đề (Tổng quát hay chuyên biệt) | Dùng cho mô hình | File mẫu (`samples/`) | Đường link dữ liệu |
|---|---|---|---|---|---|
| 6 | **MS-COCO (Karpathy / Val2017)** | **Ảnh đời sống tự nhiên phổ thông** (trong nhà, đường phố, động vật, thể thao, đồ ăn, phương tiện...) nhưng **giới hạn trong 80 lớp vật thể quen thuộc**, hầu như không có tranh vẽ/tài liệu/ảnh chuyên ngành | Eval: BLIP-2, LLaVA-1.5, LaDiC; Train/FT: BLIP-2 (Stage 1–3), LaDiC | `ms_coco.jpg` · `.json` | [Trang chủ](https://cocodataset.org/) · [Xem trên HF](https://huggingface.co/datasets/lmms-lab-encoder/COCO-Caption2017) |
| 7 | **NoCaps** | **Ảnh đời sống đa dạng từ OpenImages (~600 lớp vật thể)**, chia 3 miền so với COCO: *in-domain* (trùng COCO), *near-domain* và *out-of-domain* (vật thể lạ ngoài 80 lớp COCO như hải đăng, động vật/nhạc cụ hiếm) | BLIP-2 (chỉ đánh giá zero-shot, KHÔNG train) | `nocaps.jpg` · `.json` | [Trang chủ](https://nocaps.org/) · [Xem trên HF](https://huggingface.co/datasets/HuggingFaceM4/NoCaps) |
| 8 | **LLaVA-Bench (In-the-Wild & COCO)** | Bản COCO (30 ảnh đời sống COCO); bản **In-the-Wild** (24 ảnh đa thể loại chọn lọc: ngoài trời, nội thất/ẩm thực, tranh vẽ, meme, chữ viết/logo, cảnh bất thường *Extreme Ironing*) | LLaVA / LLaVA-1.5 (đánh giá) | `llava_bench.jpg` · `.json` | [Hugging Face (gốc)](https://huggingface.co/datasets/liuhaotian/llava-bench-in-the-wild) |

> **Lưu ý khi mở link kiểm chứng ảnh mẫu:** HF Dataset Viewer mặc định chỉ hiển thị vài chục dòng đầu của split `train`, trong khi nhiều mẫu nằm ở split `val`/`validation` (có ghi rõ `sample_id` / `image_id` trong từng file `.json`). Riêng `LLaVA-Instruct-150K` chỉ lưu JSON nhãn (ảnh gốc nằm trên MS-COCO `train2014`) và `LLaVA-Pretrain` nén ảnh trong `images.zip` nên không hiện ảnh trực tiếp trên web.

---

## 2. Cấu trúc dữ liệu gốc trong `samples/`

Trước khi biến đổi để đưa vào huấn luyện, 8 bộ dữ liệu trên thuộc 3 dạng cấu trúc nguyên bản:

### 2.1. Dạng Ảnh và câu chú thích ngắn (đại diện: MS-COCO)

Mỗi mẫu gồm một bức ảnh kèm một hoặc nhiều câu mô tả ngắn khoảng 10 từ, trình bày khách quan nội dung chính trong ảnh.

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

Các tập dữ liệu có cấu trúc gốc tương tự MS-COCO:
- **Conceptual Captions (CC3M, CC12M) và LAION-400M:** một ảnh + một câu `alt-text` thu tự động từ web nên còn nhiễu; trước khi tiền huấn luyện BLIP-2 được lọc và tạo lại bằng **CapFilt** (sinh 10 câu → CLIP giữ Top-2).
- **NoCaps:** cấu trúc tương tự MS-COCO nhưng mỗi ảnh có tới 10 câu chú thích do người viết, chứa nhiều đối tượng mới ngoài 80 lớp COCO (chỉ dùng đánh giá zero-shot, không train).
- **TextCaps:** cấu trúc tương tự MS-COCO với 5 câu mỗi ảnh, bắt buộc đọc và đưa chữ xuất hiện trong ảnh vào câu mô tả.

### 2.2. Dạng Ảnh kèm khung bao và mô tả từng vùng (đại diện: Visual Genome)

Khác với MS-COCO chỉ mô tả toàn cảnh bằng một câu, mỗi ảnh trong Visual Genome được gắn nhiều tọa độ khung bao (`bbox` chuẩn hóa `[x1, y1, x2, y2]`) cho từng vật thể, kèm thuộc tính và cụm câu mô tả riêng cho từng vùng ảnh.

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

### 2.3. Dạng Hội thoại theo chỉ dẫn (đại diện: LLaVA-Instruct & LLaVA-Bench)

Không chỉ gồm cặp ảnh–câu cố định, mỗi mẫu được tổ chức thành mảng hội thoại `conversations` gồm ba thành phần: bức ảnh (`<image>`), câu lệnh của người dùng (`human`) và câu trả lời mục tiêu (`gpt`). **LLaVA-Bench** có cấu trúc tương tự nhưng dùng cho bước đánh giá.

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

---

## 3. Cấu trúc dữ liệu huấn luyện theo từng thuật toán (làm rõ Mục 3.2.2, 3.3.2, 3.4.2)

### 3.1. BLIP-2 (VLM — Q-Former, Mục 3.2.2)

- **Nguồn & trường lấy để train:** Kho tiền huấn luyện 129M ảnh gồm 6 nguồn: **MS-COCO**, **Visual Genome**, **CC3M**, **CC12M**, **SBU** và **115M ảnh LAION-400M**.
  - Với ảnh web (CC3M, CC12M, SBU, LAION): dùng **CapFilt** sinh 10 câu tổng hợp + CLIP ViT-L/14 chấm điểm giữ **Top-2 câu sát ảnh nhất**; mỗi bước lặp lấy ngẫu nhiên 1 câu làm nhãn `T`.
  - Với **MS-COCO**: chỉ lấy ảnh gốc + tệp `captions`.
  - Với **Visual Genome**: chỉ lấy ảnh gốc + các cụm mô tả vùng `region_phrases` làm câu chú thích ngắn.
- **Có dùng `bbox` khi train không?** **KHÔNG.** Toàn bộ 6 nguồn đều đưa về chung một cấu trúc thuần **cặp `(Ảnh I, Câu chú thích T)`** (không hội thoại, không khung bao `bbox`; kể cả Visual Genome và MS-COCO đều bỏ hoàn toàn `bbox`).
- **Cấu trúc đầu vào → nhãn xác thực qua 3 bước:**
  1. **Stage 1 (học Q-Former, ảnh 224×224, khóa ViT):** cùng 1 cặp `(I, T)` chạy song song 3 mục tiêu:
     - **ITC:** mã hóa riêng ảnh `I` và câu `T` (kéo gần vector đúng cặp, đẩy xa cặp khác trong batch).
     - **ITM:** ghép `(I, T)` thành đầu vào phân loại nhị phân (khớp = 1; ghép ảnh với câu âm khó trong batch = 0).
     - **ITG:** ảnh `I` làm điều kiện, Q-Former dự đoán từng token của `T` bắt đầu từ `[DEC]`.
  2. **Stage 2 (nối LLM đóng băng, ảnh 224×224, khóa ViT & LLM):**
     - Với **OPT (Decoder-only):** Input = `[32 visual tokens]` → Ground-truth tính `L_LM` = toàn bộ câu `T`.
     - Với **FlanT5 (Encoder–Decoder):** tách `T` thành `T_pre` + `T_suf`; Input Encoder = `[32 visual tokens; T_pre]` → Ground-truth Decoder tính `L_PrefixLM` = `T_suf`.
  3. **Stage 3 (Fine-tune MS-COCO, ảnh 364×364, mở ViT + Q-Former, khóa LLM):** Input = `Ảnh COCO` + tiền tố cố định `"a photo of"` → Ground-truth tính `L_LM` = 1 trong 5 câu caption chuẩn của COCO (chỉ tính loss sau phần tiền tố).

---

### 3.2. LLaVA / LLaVA-1.5 (MLLM — Visual Instruction Tuning, Mục 3.3.2)

- **Nguồn & trường lấy để train:**
  - **Stage 1 (Feature Alignment):** tập **LCS-558K** (558K cặp ảnh + `blip_caption` lọc cân bằng khái niệm từ LAION–CC–SBU).
  - **Stage 2 (Visual Instruction Tuning):** hỗn hợp **665K mẫu** gồm **LLaVA-Instruct (158K)** trên ảnh MS-COCO, **TextCaps (22K)**, **Visual Genome (86K)**, **RefCOCO (48K)** cùng các tập VQA/OCR/ShareGPT (xem Table 7 của paper LLaVA-1.5).
- **Có dùng `bbox` khi train không?** Chia rõ 3 trường hợp (mạng **không vẽ khung bao lên ảnh** và **không đổi kiến trúc**):
  - **LCS-558K & TextCaps:** **Không** (dữ liệu không có `bbox`).
  - **LLaVA-Instruct (158K, ảnh MS-COCO):** **Không đưa `bbox` vào mạng.** Tọa độ `instances` của COCO chỉ dùng **ngoại tuyến (offline)** đưa cho text-only GPT-4 cùng 5 câu `captions` để sinh nhãn hội thoại/mô tả chi tiết/suy luận; lúc train chỉ nạp ảnh COCO gốc sạch + JSON `conversations`.
  - **Visual Genome (86K) & RefCOCO (48K) ở LLaVA-1.5 Stage 2:** **Có dùng `bbox`**, nhưng chuyển tọa độ chuẩn hóa `[x1, y1, x2, y2]` thành **chuỗi văn bản nằm ngay trong lời thoại `conversations`** (chọn ngẫu nhiên giữa 2 dạng: hỏi mô tả vùng theo tọa độ hoặc hỏi tọa độ theo cụm mô tả).
- **Cấu trúc đầu vào → nhãn xác thực qua 2 giai đoạn:**
  Mọi nguồn dữ liệu đều được chuẩn hóa về **một định dạng JSON hội thoại duy nhất** (`image` + `conversations`). Hàm mất mát Cross-Entropy (`L_LLaVA`) **chỉ tính trên token trả lời của `gpt`** và token dừng; toàn bộ token ảnh (`<image>`) và câu hỏi của `human` bị che mặt nạ (`ignore_index`):
  1. **Stage 1 (chỉ mở MLP 2 tầng, khóa ViT & LLM):** bọc mỗi cặp `(Ảnh, BLIP caption)` trong LCS-558K thành hội thoại 1 lượt với câu yêu cầu mô tả ngắn chọn ngẫu nhiên:
     ```json
     {
       "image": "00453/004539375.jpg",
       "conversations": [
         {"from": "human", "value": "Render a clear and concise summary of the photo.\n<image>"},
         {"from": "gpt",   "value": "select luxury furniture 3 - inch gel memory foam mattress topper"}
       ]
     }
     ```
  2. **Stage 2 (mở MLP + toàn bộ LLM, khóa ViT):** trộn các nguồn theo cùng schema `conversations`:
     - *LLaVA-Instruct (158K):* ảnh COCO gốc sạch + hội thoại 1 lượt (mô tả chi tiết / suy luận) hoặc nhiều lượt do GPT-4 sinh.
     - *TextCaps (22K):* gắn thêm **response-format prompt** ép mô hình xuất đúng 1 câu ngắn khi được yêu cầu:
       ```json
       {"from": "human", "value": "<image>\nProvide a one-sentence caption for the provided image."},
       {"from": "gpt",   "value": "A book titled CEO (Customer Engagement Officer) on top of a cardboard box."}
       ```
     - *Visual Genome (86K) & RefCOCO (48K):* tọa độ `bbox` chuyển thành text trong hội thoại:
       ```json
       {"from": "human", "value": "<image>\nPlease provide a short description for this region: [0.53, 0.10, 0.63, 0.33]."},
       {"from": "gpt",   "value": "the clock is green in colour."}
       ```

---

### 3.3. LaDiC (Diffusion Captioning, Mục 3.4.2)

- **Nguồn & trường lấy để train:** Chỉ dùng **MS-COCO Karpathy train** (113.287 ảnh × 5 câu caption người viết), lấy trực tiếp cặp `(Ảnh gốc, 1 câu caption)`; không tiền huấn luyện trên kho dữ liệu web.
- **Có dùng `bbox` khi train không?** **KHÔNG.** Chỉ lấy ảnh và văn bản caption, không dùng `bbox`, không dùng prompt hay hội thoại.
- **Cấu trúc đầu vào → nhãn xác thực (1 giai đoạn, mở Diffuser + `LM-head`, khóa ViT & BERT):**
  - Ảnh MS-COCO đưa về 224×224, trích lưới đặc trưng `V` qua ViT đóng băng của `BLIP_base` để làm điều kiện chú ý chéo (*cross-attention*) trong mọi tầng Diffuser.
  - Câu caption được cắt/đệm cố định **24 vị trí token** (các token đặc biệt như `[PAD]` gán vector 0 để mô hình tự học vị trí kết thúc câu), đi qua 6 tầng dưới của `BERT_base` tạo biểu diễn liên tục `x_0` làm nhãn đích cho `L_latent` (MSE), đồng thời chuỗi từ gốc `w_1, ..., w_n` làm nhãn đích cho `L_caption` (Cross-Entropy).

---

## 4. Tập ảnh kết quả (`results/`)

![So sánh kết quả LaDiC, BLIP-2 và LLaVA-1.5 trên ảnh MS-COCO 000000039769](results/result_comparison_000000039769.png)

- Kết quả chạy đồng bộ qua `captioning.ModelPool` trên NVIDIA A100-SXM4-40GB (`bfloat16`, đã `warm_up`) cho ảnh `samples/ms_coco.jpg`; số liệu chi tiết lưu tại `results/demo_a100.json`.
