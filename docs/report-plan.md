# Kế hoạch Thực hiện Báo cáo Đồ án 2.4: Khảo sát Image2Text (Trọng tâm BLIP-2 & LLaVA)

## Mục tiêu & Định hướng Cốt lõi (Goal Description)

Biên soạn hoàn chỉnh báo cáo khoa học bằng **Tiếng Việt** tại [main.tex](file:///d:/uni-2026/Image2Text/report/main.tex) (chuẩn ACM `sigconf` 2 cột, độ dài mục tiêu **10–12 trang**) cho đề tài:
> **Đồ án 2.4:** *Khảo sát sinh câu chú thích từ ảnh (Image2Text) dựa vào mô hình Diffusion và mô hình ngôn ngữ trực quan (VLM) BLIP-2 hay mô hình ngôn ngữ lớn đa phương thức (Multimodal LLM) LLaVA.*

Bản kế hoạch đã được hiệu chỉnh theo toàn bộ yêu cầu chốt của bạn, bám sát 4 nguyên tắc xuyên suốt:
1. **Tập trung tuyệt đối vào Image Captioning, không lan man:** Lược bỏ toàn bộ các tác vụ phụ không thuộc phạm vi chú thích ảnh trong bài báo gốc (như VQAv2/GQA, Image-Text Retrieval của BLIP-2 hay trắc nghiệm ScienceQA của LLaVA). Mọi phân tích kiến trúc, hàm mất mát và thực nghiệm đều quy chiếu trực tiếp về bài toán **sinh câu chú thích từ ảnh**.
2. **Đào sâu quy trình huấn luyện & bản chất dữ liệu huấn luyện:** Chỉ rõ nguồn gốc, cách gán nhãn/làm sạch dữ liệu, định dạng cụ thể của từng mẫu `(Input, Ground-Truth)`, khối nào đóng băng (`Frozen`) – khối nào cập nhật (`Trainable`), và hàm mất mát tính trên những token nào qua từng giai đoạn.
3. **Làm rõ quy trình thực thi Image Captioning khi suy luận:** Đối chiếu tường minh thao tác vận hành thực tế — từ tiền xử lý ảnh, cơ chế truyền tiền tố mồi (`"a photo of"`) ở BLIP-2 đến yêu cầu bắt buộc về Chat Template và thiết kế câu lệnh **Prompt ($X_q$)** để điều khiển độ dài/mức độ chi tiết ở LLaVA.
4. **Hướng dẫn bài bản cách huấn luyện thích nghi sang miền dữ liệu mới (Domain Adaptation):** Xây dựng quy trình thực tiễn (chuẩn bị dữ liệu miền đích, chọn mở khóa tham số / LoRA theo mức độ lệch miền, thiết lập loss & kiểm soát ảo giác chuyên ngành).

```mermaid
flowchart TD
    C1["Chương 1: Giới thiệu, Phát biểu bài toán Image2Text & Ẩn số 3 công đoạn"] --> C2["Chương 2: Tiến hóa giải pháp & So sánh SOTA theo 3 công đoạn"]
    C2 --> C3["Chương 3: Phương pháp BLIP-2 & LLaVA cho Image Captioning"]
    C3 --> C3A["3.2 & 3.3: Kiến trúc + Dữ liệu & Huấn luyện + Quy trình Prompt khi Suy luận"]
    C3 --> C3B["3.4: Chiến lược Huấn luyện sang Domain khác (Domain Adaptation)"]
    C3 --> C3C["3.5: Bảng đối chiếu BLIP-2 vs. LLaVA & Khung định vị Diffusion"]
    C3A --> C4["Chương 4: Thực nghiệm Captioning, Thách thức dữ liệu & Quan hệ Loss-Metric"]
    C3B --> C4
    C3C --> C4
    C4 --> C5["Chương 5: Kết luận, Khuyến nghị chọn mô hình & Lộ trình Diffusion"]
```

---

## Các Quyết định Thiết kế đã Thống nhất (User Review Required)

> [!IMPORTANT]
> **4 thiết lập đã chốt cho bản thảo:**
> 1. **Ngôn ngữ:** Toàn bộ báo cáo [main.tex](file:///d:/uni-2026/Image2Text/report/main.tex) được trình bày bằng **Tiếng Việt học thuật** (giữ thuật ngữ gốc tiếng Anh chuẩn trong ngoặc ở lần xuất hiện đầu). Cấu hình LaTeX tương thích cả `pdfLaTeX` (Overleaf & MiKTeX qua mã hóa font `T5` + `babel` tiếng Việt) lẫn `XeLaTeX`/`LuaLaTeX`.
> 2. **Chương 1 & 2:** Việt hóa súc tích, đồng bộ hóa **Framework 3 công đoạn** kèm **ẩn số cần tìm**, bổ sung BLIP-2, LLaVA và Diffusion vào bảng đối chiếu khuyết điểm theo đúng [Lỗi-thường-gặp.md](file:///d:/uni-2026/Image2Text/Lỗi-thường-gặp.md).
> 3. **Phạm vi phương pháp:** Đi sâu trọn vẹn **BLIP-2 và LLaVA** cho Image Captioning; phần **Diffusion** đặt thành 1 tiểu mục khung định vị ngắn gọn ở cuối Chương 3 và nêu trong Hướng phát triển ở Chương 5.
> 4. **Thực nghiệm & Code minh họa:** Tổng hợp số liệu thực nghiệm Image Captioning chuẩn hóa từ các bài báo gốc & khảo sát IJCAI 2025, kết hợp tạo script Python [demo_captioning.py](file:///d:/uni-2026/Image2Text/experiments/demo_captioning.py) minh họa trực tiếp cách truyền prompt/tiền tố khi chạy chú thích ảnh với BLIP-2 và LLaVA-1.5.

---

## Chi tiết Thay đổi Đề xuất (Proposed Changes)

### Thành phần 1: Cấu hình Tiếng Việt cho `acmart`, Chương 1 & Chương 2

#### [MODIFY] [main.tex](file:///d:/uni-2026/Image2Text/report/main.tex)

1. **Cấu hình Preamble Tiếng Việt & Tiêu đề chuẩn Đề tài 2.4:**
   - Thiết lập nhánh kiểm tra trình biên dịch bằng `iftex` để gõ tiếng Việt UTF-8 không lỗi font trên cả `pdflatex` (Overleaf/MiKTeX) và `xelatex`:
     ```latex
     \usepackage{iftex}
     \ifPDFTeX
       \usepackage[utf8]{inputenc}
       \usepackage[T5]{fontenc}
     \fi
     \usepackage[vietnamese]{babel}
     \usepackage{tikz, algorithm, algpseudocode, multirow}
     ```
   - Cập nhật tiêu đề tiếng Việt khớp đề tài:
     ```latex
     \title[Khảo sát sinh câu chú thích từ ảnh (Image2Text)]{Khảo sát sinh câu chú thích từ ảnh (Image2Text) dựa vào mô hình Diffusion, mô hình ngôn ngữ trực quan BLIP-2 và mô hình ngôn ngữ lớn đa phương thức LLaVA}
     ```
   - Chuẩn hóa thông tin tác giả & giảng viên hướng dẫn (Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM; xóa email mẫu `larst@affiliation.org`), dịch `abstract` và `keywords` sang tiếng Việt súc tích.

2. **Chương 1 – Giới thiệu (`\section{Giới thiệu}`):**
   - Việt hóa cô đọng *1.1. Bối cảnh chung*, *1.2. Động lực nghiên cứu* (Ý nghĩa khoa học & thực tiễn), *1.4. Đóng góp của báo cáo*.
   - **Tinh chỉnh Mục 1.3 (`Phát biểu bài toán`) — Khắc phục Lỗi #1 & #2:**
     - Định nghĩa rõ **Đầu vào:** Ảnh số $I \in \mathbb{R}^{H \times W \times C}$ và câu lệnh điều khiển tùy chọn (textual prompt) $P$ quy định độ dài, phong cách hoặc khía cạnh cần mô tả. **Đầu ra:** Chuỗi từ chú thích $Y = (y_1, \dots, y_T)$ đảm bảo ngữ pháp, trung thực thị giác (không ảo giác) và bao quát ngữ cảnh.
     - Chuẩn hóa **Framework tổng quát 3 công đoạn** (chưa gắn cứng phương pháp cụ thể) và chỉ rõ **ẩn số toán học cần tìm** ở từng công đoạn:
       1. *Công đoạn 1 – Mã hóa đặc trưng thị giác ($f_{\phi_v}$):* Ẩn số là tham số bộ mã hóa $\phi_v$ và biểu diễn đặc trưng thị giác $V = f_{\phi_v}(I) \in \mathbb{R}^{N_v \times d_v}$ (xác định độ mịn vùng/lưới $N_v$ và chiều đặc trưng $d_v$).
       2. *Công đoạn 2 – Liên kết và căn chỉnh đa phương thức ($g_{\phi_b}$):* Ẩn số là tham số cầu nối $\phi_b$ và chuỗi token thị giác đã ánh xạ sang không gian ngôn ngữ $H_v = g_{\phi_b}(V) \in \mathbb{R}^{M \times d_t}$ (với số lượng token $M$ phản ánh mức độ nén thông tin).
       3. *Công đoạn 3 – Giải mã sinh câu chú thích có điều kiện ($h_{\phi_l}$):* Ẩn số là tham số bộ giải mã ngôn ngữ $\phi_l$ và chuỗi từ tối ưu $Y^* = \arg\max_Y P(Y \mid H_v, P; \phi_l)$ cùng cơ chế suy luận (tuần tự tự hồi quy hay khử nhiễu song song).

3. **Chương 2 – Các công trình nghiên cứu liên quan (`\section{Các công trình nghiên cứu liên quan}`):**
   - Việt hóa ngắn gọn quá trình phát triển 4 giai đoạn (2015–2022) và các bảng tổng hợp dựa trên khảo sát của Stefanini et al.
   - **Mở rộng đối chiếu SOTA hiện đại — Khắc phục Lỗi #3 & #8:** Đưa **BLIP-2, LLaVA và Diffusion Captioning** vào bảng so sánh chung theo đúng 3 công đoạn của Mục 1.3; chỉ rõ **khuyết điểm tồn đọng ở từng công đoạn** về cả **độ chính xác ngữ nghĩa** (câu ngắn khuôn mẫu kiểu COCO, không điều khiển được mức độ chi tiết theo ý người dùng, dễ nhầm khái niệm hiếm) lẫn **độ phức tạp tính toán** (chi phí tiền huấn luyện end-to-end khổng lồ của VLP truyền thống và độ trễ giải mã tuần tự) $\rightarrow$ dẫn dắt trực tiếp sang Chương 3.

---

### Thành phần 2: Chương 3 – Phương pháp cho Image Captioning (Trọng tâm Dữ liệu, Huấn luyện, Suy luận & Domain Adaptation)

#### [MODIFY] [main.tex](file:///d:/uni-2026/Image2Text/report/main.tex)

Chương 3 (`\section{Phương pháp}`) được tổ chức thành 5 mục chặt chẽ, **chỉ xoay quanh bài toán Image Captioning**, loại bỏ hoàn toàn các nhánh VQA/Retrieval/ScienceQA lan man, và đi sâu trả lời các câu hỏi cốt lõi về dữ liệu huấn luyện, quy trình suy luận và chuyển miền:

#### Mục 3.1. Sơ đồ tổng quát ánh xạ vào Framework 3 công đoạn
- Hình vẽ sơ đồ khối vector bằng **TikZ** đặt song song dòng chảy dữ liệu của **BLIP-2** (nút cổ chai Q-Former nén $N_v=257$ patch xuống $M=32$ query tokens giữa ViT đóng băng và LLM đóng băng) và **LLaVA** (chiếu toàn bộ $N_v=256/576$ patch qua ma trận/MLP $W$ ghép cùng token câu lệnh Prompt $H_q$ đưa vào LLM tinh chỉnh theo chỉ dẫn).

#### Mục 3.2. Sinh chú thích ảnh với Mô hình Ngôn ngữ – Thị giác BLIP-2
1. **Nguyên lý & Kiến trúc theo 3 công đoạn:**
   - *Công đoạn 1:* Frozen ViT (CLIP ViT-L/14 hoặc EVA-CLIP ViT-g/14), trích xuất đặc trưng tầng áp chót $V \in \mathbb{R}^{257 \times d_v}$.
   - *Công đoạn 2:* **Q-Former** (188M tham số, khởi tạo từ $\text{BERT}_{\text{base}}$) dùng $K=32$ vector truy vấn học được $Q \in \mathbb{R}^{32 \times 768}$ trích xuất thông tin thị giác gắn với ngôn ngữ qua Cross-Attention (chèn cách tầng), xuất $Z \in \mathbb{R}^{32 \times 768}$ rồi chiếu qua tầng tuyến tính $W_{\text{FC}}$ thành $H_v \in \mathbb{R}^{32 \times d_{\text{LLM}}}$ (đóng vai trò *soft visual prompts*).
   - *Công đoạn 3:* Frozen LLM (nhánh Decoder-only OPT hoặc Encoder-Decoder FlanT5) sinh câu chú thích từ $H_v$.
2. **Dữ liệu huấn luyện & Quy trình huấn luyện 3 bước cho Image Captioning *(Trọng tâm – Khắc phục Lỗi #4)*:**
   - **Bản chất & Cách làm sạch dữ liệu tiền huấn luyện (129M ảnh):** Kết hợp tập gán nhãn thủ công (COCO, Visual Genome) với tập thu thập tự động từ `alt-text` trên web (CC3M, CC12M, SBU, LAION-115M). Do câu mô tả trên web rất nhiễu, BLIP-2 áp dụng cơ chế **CapFilt**: dùng mô hình $\text{BLIP}_{\text{large}}$ sinh thêm 10 câu chú thích tổng hợp cho mỗi ảnh web, dùng CLIP ViT-L/14 chấm điểm tương đồng ảnh–câu để lọc giữ lại **Top-2 câu sát ảnh nhất** làm nhãn huấn luyện (ground-truth).
   - **Bước 1 – Tiền huấn luyện học biểu diễn (Stage 1, 250k bước):**
     - *Mẫu dữ liệu:* Cặp $(I, T)$ gồm ảnh $224^2$ và 1 câu chú thích $T$.
     - *Tham số:* Đóng băng ViT ($\phi_v$); chỉ cập nhật Q-Former ($\theta_{\text{Q-Former}}$).
     - *Vì sao cần kết hợp 3 hàm mất mát $\mathcal{L}_{\text{ITC}} + \mathcal{L}_{\text{ITG}} + \mathcal{L}_{\text{ITM}}$ cho Captioning?* Giải thích rõ vai trò bổ trợ của 3 mặt nạ chú ý: $\mathcal{L}_{\text{ITG}}$ (mặt nạ nhân quả đa phương thức với token `[DEC]`) trực tiếp dạy Q-Former nén thông tin cần thiết để sinh câu chú thích, trong khi $\mathcal{L}_{\text{ITC}}$ (tương phản với in-batch negatives) và $\mathcal{L}_{\text{ITM}}$ (phân loại nhị phân với hard negatives) ép 32 queries loại bỏ nhiễu nền, chỉ giữ đặc trưng khớp ngữ nghĩa văn bản — nếu bỏ Stage 1 thì LLM đóng băng ở Stage 2 không thể căn chỉnh thị giác–ngôn ngữ.
   - **Bước 2 – Tiền huấn luyện học sinh ngôn ngữ (Stage 2, 80k bước):**
     - *Tham số:* Đóng băng cả ViT lẫn LLM; chỉ cập nhật Q-Former (nhánh ảnh) + $W_{\text{FC}}$ (~104M–108M tham số).
     - *Định dạng Ground-truth & Loss:* Với OPT, input là $[H_v]$, ground-truth là toàn bộ câu $T$, tối ưu hàm tự hồi quy $\mathcal{L}_{\text{LM}}$; với FlanT5, tách câu $T = (T_{\text{prefix}}, T_{\text{suffix}})$, đưa $[H_v; T_{\text{prefix}}]$ vào Encoder và tính $\mathcal{L}_{\text{PrefixLM}}$ trên $T_{\text{suffix}}$ ở Decoder.
   - **Bước 3 – Tinh chỉnh chuyên biệt cho Image Captioning (Downstream Fine-tuning trên MS-COCO):**
     - *Mẫu dữ liệu:* Ảnh COCO tăng độ phân giải lên $364 \times 364$, ghép với tiền tố mồi cố định $P_{\text{init}} = \text{\texttt{"a photo of"}}$, Ground-truth là các câu chú thích chuẩn do người gán nhãn (5 câu/ảnh, dài trung bình ~10 từ).
     - *Tham số & Loss:* **Giữ đóng băng LLM**, nhưng **mở khóa cập nhật đồng thời cả ViT ($\phi_v$) lẫn Q-Former và $W_{\text{FC}}$** bằng hàm Cross-Entropy $\mathcal{L}_{\text{LM}}$ (không cần dùng RL/SCST mà vẫn vượt 145 CIDEr).
3. **Khi thực hiện Image Captioning với BLIP-2 thì cần làm gì? *(Quy trình suy luận – Khắc phục Lỗi #5)*:**
   - Trình bày rõ các bước thực thi & giải thuật suy luận: (1) Chuẩn hóa kích thước ảnh ($224^2$ cho zero-shot hoặc $364^2$ cho bản fine-tune COCO); (2) Không bắt buộc câu lệnh phức tạp — truyền chuỗi rỗng hoặc tiền tố mồi ngắn `"a photo of"` (với OPT) hoặc chỉ dẫn ngắn `"a short image description:"` (với FlanT5) ngay sau 32 token thị giác $H_v$; (3) Giải mã bằng **Beam Search** (`num_beams = 5`, điều chỉnh `length_penalty`) và hậu xử lý cắt bỏ tiền tố.

#### Mục 3.3. Sinh chú thích ảnh theo chỉ dẫn với Mô hình LLaVA (và LLaVA-1.5)
1. **Nguyên lý & Kiến trúc theo 3 công đoạn:**
   - *Công đoạn 1:* Frozen CLIP ViT-L/14 trích xuất toàn bộ lưới đặc trưng tầng áp chót $Z_v = g(X_v) \in \mathbb{R}^{N_v \times 1024}$ ($N_v = 256$ với ảnh $224^2$ ở LLaVA-1.0; nâng lên $N_v = 576$ với ảnh $336^2$ ở LLaVA-1.5).
   - *Công đoạn 2:* Không nén số lượng token như Q-Former mà dùng phép chiếu tuyến tính $H_v = W \cdot Z_v$ (LLaVA-1.0) hoặc mạng **MLP 2 tầng có kích hoạt GELU** (LLaVA-1.5) ánh xạ toàn bộ $N_v$ patch sang không gian từ vựng của LLM ($H_v \in \mathbb{R}^{N_v \times 4096}$) $\rightarrow$ bảo toàn chi tiết không gian cục bộ phục vụ mô tả chi tiết.
   - *Công đoạn 3:* LLM tự hồi quy Vicuna (7B/13B) xử lý chuỗi ghép giữa token ảnh $H_v$ và token câu lệnh $H_q$ để sinh câu chú thích $X_a$.
2. **Dữ liệu huấn luyện & Quy trình Visual Instruction Tuning 2 giai đoạn *(Trọng tâm – Khắc phục Lỗi #4)*:**
   - **Giai đoạn 1 – Tiền huấn luyện căn chỉnh đặc trưng (Feature Alignment trên CC-595K):**
     - *Cách lọc & đóng gói dữ liệu:* Lọc từ CC3M xuống **595K cặp `(Ảnh, Caption)`** có phân phối khái niệm cân bằng; chuyển đổi mỗi cặp thành mẫu chỉ dẫn 1 lượt `Human: <image>\n<X_q> ### Assistant: <X_c> ###`, trong đó $X_q$ lấy ngẫu nhiên từ tập câu lệnh yêu cầu mô tả ngắn bức ảnh và Ground-truth $X_a = X_c$ là câu caption gốc.
     - *Tham số & Loss:* **Đóng băng cả CLIP ViT lẫn Vicuna LLM**, **chỉ cập nhật bộ chiếu $W$** (1 epoch) để dạy $W$ đóng vai trò "visual tokenizer" cho LLM.
   - **Giai đoạn 2 – Tinh chỉnh toàn trình theo chỉ dẫn thị giác (End-to-End Instruction Tuning):**
     - *Cách xây dựng Ground-truth mô tả ảnh chi tiết bằng GPT-4 (`LLaVA-Instruct-158K`):* Phân tích rõ cách tác giả mã hóa mỗi ảnh COCO bằng **2 nguồn nhãn ký hiệu xác thực**: (1) 5 câu chú thích ngắn của người và (2) danh sách tọa độ khung bao đối tượng `nhãn: [x1, y1, x2, y2]` để nhắc text-only GPT-4 sinh ra tập **23K mẫu Mô tả chi tiết (*Detailed Description*)** giàu thông tin thuộc tính/bố cục không gian, kết hợp cùng dữ liệu hỏi–đáp không gian (*58K Conversation*) và suy luận ngữ cảnh (*77K Complex Reasoning*) giúp mô hình mô tả chính xác mối quan hệ giữa các vật thể.
     - *Bổ sung quan trọng ở LLaVA-1.5 cho Captioning đa độ dài:* Giải thích việc trộn thêm dữ liệu kèm **prompt chỉ định định dạng đầu ra (response-format prompting)** để mô hình biết phân biệt khi nào cần sinh 1 câu ngắn gọn kiểu COCO và khi nào cần sinh đoạn mô tả dài chi tiết.
     - *Tham số & Mặt nạ hàm mất mát (Loss Masking):* **Đóng băng CLIP ViT**, **cập nhật đồng thời cả bộ chiếu $W$ LẪN toàn bộ trọng số LLM $\phi_l$** (3 epochs). Hàm Cross-Entropy tự hồi quy **chỉ đánh mặt nạ tính loss trên các token thuộc phần trả lời của `Assistant:` và token kết thúc**, tuyệt đối không tính loss trên token ảnh và câu prompt của `Human:`:
       $$\mathcal{L}_{\text{LLaVA}}(\theta) = -\sum_{i \in \mathcal{I}_{\text{ans}}} \log p_\theta\!\left(x_i \mid X_v, X_{\text{instruct}, <i}, X_{a, <i}\right)$$
3. **Khi thực hiện Image Captioning với LLaVA thì cần làm gì? *(Quy trình suy luận – Khắc phục Lỗi #5)*:**
   - Nhấn mạnh sự khác biệt cốt lõi so với mô hình captioning truyền thống: LLaVA **bắt buộc phải đặt ảnh và câu lệnh vào đúng khung hội thoại (Chat Template: `USER: <image>\n<Prompt> ASSISTANT:`) và cung cấp một câu Prompt điều khiển ($X_q$) rõ ràng**:
     - *Sinh chú thích ngắn chuẩn benchmark (Concise Captioning):* Truyền prompt giới hạn độ dài, ví dụ `"Briefly describe the image in one concise sentence."`
     - *Sinh chú thích chi tiết giàu ngữ cảnh (Detailed Captioning):* Truyền prompt mở rộng, ví dụ `"Describe this image in detail, including objects, attributes, and spatial layout."`
     - *Sinh chú thích hướng mục tiêu (Targeted/Domain Captioning):* Truyền prompt chỉ định vùng/khía cạnh cần tập trung (ví dụ hành động, biển báo, lỗi sản phẩm).
   - Thiết lập giải mã: Ghép $N_v$ visual tokens thay vào vị trí `<image>`, chọn `temperature = 0` (Greedy) hoặc thấp (`0.2`) để giảm thiểu ảo giác đối tượng, giới hạn `max_new_tokens` phù hợp với độ dài mong muốn.
   - Lập **Bảng tóm tắt đối chiếu trực quan quy trình Huấn luyện & Suy luận Captioning** giữa BLIP-2 và LLaVA.

#### Mục 3.4. Chiến lược Huấn luyện Thích nghi sang Miền Dữ liệu Khác (Domain Adaptation cho Image Captioning)
Trình bày quy trình thực hành chuẩn mực gồm **3 bước** khi người nghiên cứu muốn đưa BLIP-2 hoặc LLaVA sang bài toán chú thích ảnh miền chuyên biệt (như y tế X-quang/CT, giao thông Việt Nam, viễn thám, thương mại điện tử):
1. **Bước 1 – Chuẩn bị và định dạng dữ liệu miền đích:**
   - *Với BLIP-2:* Xây dựng cặp `(Ảnh miền đích, Câu chú thích chuẩn)` kèm tiền tố đặc trưng miền (ví dụ `"an X-ray image showing"`). Nếu dữ liệu thu thập tự động có nhiễu, dùng bộ lọc tương đồng chuyên miền (như BiomedCLIP) theo cơ chế CapFilt.
   - *Với LLaVA:* Đóng gói dữ liệu về chuẩn JSON chỉ dẫn `[{"from": "human", "value": "<image>\n<Prompt miền đích>"}, {"from": "gpt", "value": "<Chú thích chuyên ngành>"}]`. Có thể tận dụng LLM để chuyển đổi báo cáo/nhãn có sẵn của chuyên gia (metadata, nhãn vùng bệnh lý) thành cả 2 dạng nhãn: chú thích tóm tắt và mô tả chi tiết.
2. **Bước 2 – Lựa chọn thành phần mở khóa & Tinh chỉnh hiệu quả tham số (PEFT/LoRA) theo độ lệch miền:**
   - *Kịch bản A – Miền gần ảnh tự nhiên, dữ liệu vừa/nhỏ (vài nghìn – vài chục nghìn ảnh, ví dụ giao thông, sản phẩm):* Giữ đóng băng Visual Encoder. Trên BLIP-2: chỉ fine-tune **Q-Former + $W_{\text{FC}}$** (đóng băng ViT & LLM). Trên LLaVA: mở khóa **MLP $W$ + gắn LoRA/QLoRA** ($r=16..64$) lên LLM (chỉ huấn luyện $<2\%$ tham số, chạy vừa trên 1 GPU 16–24GB VRAM, chống overfitting).
   - *Kịch bản B – Miền lệch xa ảnh tự nhiên (ảnh y khoa, vệ tinh) hoặc đổi ngôn ngữ đầu ra (ví dụ sinh chú thích Tiếng Việt):*
     - Nếu lệch miền thị giác nặng: Mở khóa các tầng cuối của ViT với tốc độ học nhỏ ($10^{-5}$) hoặc thay bằng Visual Encoder chuyên miền (như BiomedCLIP/RemoteCLIP).
     - Nếu đổi Visual Encoder hoặc thay LLM sang backbone Tiếng Việt: **Bắt buộc thực hiện lại Giai đoạn 1 (Feature Alignment)** chỉ huấn luyện bộ nối ($W$ hoặc Q-Former) trên tập cặp ảnh–câu mới để đồng bộ không gian biểu diễn trước khi chạy Giai đoạn 2 (LoRA Instruction Tuning).
3. **Bước 3 – Kiểm soát Overfitting & Ảo giác miền chuyên biệt:** Điều chỉnh trọng số/early stopping và kiểm tra độ chính xác thực thể chuyên ngành (tránh mô hình sinh văn phong trôi chảy nhưng sai thực tế ảnh).

#### Mục 3.5. Tổng hợp So sánh BLIP-2 vs. LLaVA & Khung định vị Mô hình Diffusion
- **Bảng đối chiếu toàn diện BLIP-2 vs. LLaVA** cho Image Captioning (cơ chế nén token $32$ vs. $256/576$, dữ liệu học, đóng băng/mở khóa LLM, yêu cầu prompt khi suy luận, chi phí attention $\mathcal{O}((M+L)^2)$, ưu/nhược điểm).
- **Khung định vị ngắn gọn cho Diffusion Captioning (~1 đoạn súc tích):** Nêu nguyên lý khử nhiễu song song phi tự hồi quy $Y_K \rightarrow \dots \rightarrow Y_0$ (Bit Diffusion, SCD-Net, LaDiC) như nhánh giải quyết độ trễ tuần tự ở Công đoạn 3, giữ chỗ kết nối cho hướng phát triển tiếp theo.

---

### Thành phần 3: Chương 4 – Cài đặt & Thử nghiệm Image Captioning và Chương 5 – Kết luận

#### [MODIFY] [main.tex](file:///d:/uni-2026/Image2Text/report/main.tex)

1. **Chương 4 – Cài đặt và thử nghiệm (`\section{Cài đặt và thử nghiệm}`) — Khắc phục Lỗi #6 & #7:**
   - **4.1. Mục đích & Môi trường thử nghiệm:** Đánh giá chất lượng chú thích ngắn chuẩn mực vs. chú thích chi tiết theo prompt, khả năng tổng quát hóa sang đối tượng mới, hiện tượng ảo giác và chi phí tính toán. Mô tả môi trường phần cứng/phần mềm thực thi script minh họa (`PyTorch`, HuggingFace `transformers`, lượng tử hóa 4-bit/FP16 cho `blip2-opt-2.7b` / `blip2-flan-t5-xl` và `llava-1.5-7b-hf`).
   - **4.2. Tập dữ liệu học & kiểm thử cùng các thách thức đặc thù *(Khắc phục Lỗi #7)*:**
     - Tập trung phân tích sâu các tập dữ liệu **Image Captioning**: **MS-COCO (Karpathy split)** (quy mô 113.287 train / 5.000 val / 5.000 test, quy trình crowdsourcing 5 câu/ảnh khách quan; thách thức: cảnh nhiều vật thể che khuất, đếm số lượng), **NoCaps** (4.500 val / 10.600 test chia 3 miền in/near/out-of-domain với ~600 lớp OpenImages chưa từng gặp trong COCO; thách thức: *khái niệm đuôi dài / vật thể mới*), tập **Detailed Description của LLaVA-Bench** (thách thức: *chi tiết nhỏ độ phân giải cao và bẫy tổ hợp thuộc tính*), và **FOIL** (thách thức: *phát hiện ảo giác sai 1 đối tượng*).
   - **4.3. Độ đo đánh giá & Mối liên hệ với Hàm mất mát *(Khắc phục Lỗi #6)*:**
     - *Độ đo chất lượng chú thích:* Nhóm dựa trên n-gram/đồ thị có tham chiếu (**BLEU-4, METEOR, CIDEr, SPICE**), nhóm học biểu diễn đa phương thức (**CLIP-S, RefCLIP-S, PAC-S++, BRIDGE**), và độ đo nhạy ảo giác (**CHAIR / FOIL accuracy**).
     - *Độ đo độ phức tạp tính toán:* Tổng tham số, số tham số huấn luyện, số visual tokens đưa vào LLM ($32$ vs. $576$), VRAM tiêu thụ và thời gian suy luận mỗi ảnh.
     - *Phân tích mối liên hệ Loss Function $\leftrightarrow$ Metric ("Học một đằng, đánh giá một nẻo"):* Lý giải rõ vì sao cùng tối ưu Cross-Entropy mức từ ($\mathcal{L}_{\text{XE}}$), khi BLIP-2 học trên nhãn ngắn COCO (~10 từ) thì khớp hoàn hảo với CIDEr (**146,0**), nhưng khi LLaVA-1.5 học trên nhãn mô tả dài của GPT-4 (~49,5 từ) thì CIDEr sụp đổ xuống **0,3** do phạt độ dài n-gram so với câu tham chiếu ngắn COCO, trong khi các độ đo ngữ nghĩa ảnh–văn bản trực tiếp như **CLIP-S (0,813)** và **BRIDGE (0,898)** lại ghi nhận chất lượng mô tả vượt trội (dẫn chứng số liệu chuẩn từ Sarto et al., IJCAI 2025).
   - **4.4. Kết quả thực nghiệm & Thảo luận:**
     - **Bảng định lượng 1:** Đối chiếu các mô hình truyền thống (Show & Tell, Up-Down, $\mathcal{M}^2$, VinVL, SimVLM) với **BLIP-2** và **LLaVA-1.5** (ở cả 2 chế độ: prompt yêu cầu mô tả ngắn vs. prompt mô tả chi tiết mặc định) trên MS-COCO và NoCaps qua cả độ đo n-gram lẫn CLIP-S / PAC-S++ / BRIDGE.
     - **Bảng định lượng 2:** Đối chiếu chi phí tính toán (tổng tham số, tham số huấn luyện, số token thị giác $M$, VRAM suy luận) và điểm chất lượng mô tả chi tiết trên LLaVA-Bench.
     - **Phân tích định tính (Qualitative Analysis):** Đối chiếu câu chú thích thực tế sinh bởi BLIP-2 và LLaVA-1.5 khi thay đổi câu lệnh Prompt trên các ca điển hình (ảnh sinh hoạt đa đối tượng, ảnh ngữ cảnh bất thường, và ca lỗi ảo giác tổ hợp *"bag-of-patches"*).

2. **Chương 5 – Kết luận và hướng phát triển (`\section{Kết luận và hướng phát triển}`):**
   - Đúc kết ngắn gọn bài học cốt lõi và khuyến nghị thực tiễn (khi nào chọn BLIP-2, khi nào chọn LLaVA, chiến lược chuyển miền).
   - Nêu 3 hướng phát triển trọng tâm: (1) Triển khai khảo sát sâu và thực nghiệm nhánh **Diffusion Captioning phi tự hồi quy** của Đề tài 2.4; (2) Nén token thị giác & kiểm soát ảo giác cho chú thích ảnh chi tiết; (3) Chuẩn hóa đánh giá bằng độ đo không phụ thuộc tham chiếu ngắn và thích nghi cho miền dữ liệu Tiếng Việt.

---

### Thành phần 4: Cập nhật Tài liệu tham khảo & Script Python Minh họa Captioning

#### [MODIFY] [references.bib](file:///d:/uni-2026/Image2Text/report/references.bib)
- Xóa mục mẫu `bush:1945:awmt`.
- Bổ sung đầy đủ BibTeX chuẩn cho các công trình dùng trong Chương 3 & 4: BLIP (`li2022blip`), OPT (`zhang2022opt`), Flan-T5 (`chung2022flant5`), Vicuna (`chiang2023vicuna`), EVA-CLIP (`fang2023eva`), LoRA (`hu2022lora`), NoCaps (`agrawal2019nocaps`), CLIPScore (`hessel2021clipscore`), PAC-S/BRIDGE (`sarto2023pacs`, `sarto2024bridge`), CHAIR (`rohrbach2018chair`), FOIL (`shekhar2017foil`).

#### [NEW] [demo_captioning.py](file:///d:/uni-2026/Image2Text/experiments/demo_captioning.py)
- Viết script Python rõ ràng, có chú thích tiếng Việt minh họa trọn vẹn **quy trình thực hiện Image Captioning** ở Chương 3 & 4:
  - Hàm chạy **BLIP-2** (`Salesforce/blip2-opt-2.7b`): tiền xử lý ảnh, truyền tiền tố `"a photo of"`, giải mã Beam Search.
  - Hàm chạy **LLaVA-1.5** (`llava-hf/llava-1.5-7b-hf`, hỗ trợ nạp 4-bit `bitsandbytes` tiết kiệm VRAM): đóng gói đúng Chat Template `USER: <image>\n<prompt>\nASSISTANT:` với 2 chế độ prompt (*chú thích ngắn 1 câu* vs. *chú thích chi tiết*), đo thời gian suy luận, độ dài từ và xuất bảng kết quả Markdown/LaTeX.

---

## Kế hoạch Kiểm chứng (Verification Plan)

### Kiểm tra Tự động (Automated Tests)
1. **Biên dịch LaTeX Tiếng Việt ra PDF bằng MiKTeX trên máy:**
   ```powershell
   Set-Location "d:\uni-2026\Image2Text\report"
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```
   Kiểm tra mã thoát `0`, không lỗi font dấu tiếng Việt (`T5`), không còn trích dẫn `[?]` và tổng số trang nằm gọn trong khoảng **10–12 trang**.
2. **Kiểm tra cú pháp script Python:**
   ```powershell
   python -m py_compile "d:\uni-2026\Image2Text\experiments\demo_captioning.py"
   ```
3. **Kiểm tra hiển thị trực quan `main.pdf`:**
   Đọc ảnh từng trang của `d:\uni-2026\Image2Text\report\main.pdf` để kiểm tra bố cục 2 cột, bảng biểu không tràn lề, sơ đồ TikZ rõ nét và công thức hiển thị chuẩn.

### Kiểm tra Đối chiếu Học thuật (Rubric Verification)
- [ ] Toàn bộ nội dung bằng **Tiếng Việt** mạch lạc, **chỉ tập trung vào Image Captioning** (không lan man VQA/Retrieval/ScienceQA).
- [ ] Khắc phục trọn vẹn 8 điểm trong [Lỗi-thường-gặp.md](file:///d:/uni-2026/Image2Text/Lỗi-thường-gặp.md) (ẩn số 3 công đoạn, bảng SOTA cùng trục, ground-truth & hàm loss, tiến trình học & suy luận, thách thức dữ liệu, độ phức tạp tính toán & quan hệ Loss–Metric).
- [ ] Trả lời tường minh 3 câu hỏi thực hành: *Dữ liệu & cách huấn luyện từng bước*, *Cần làm gì/cung cấp prompt ra sao khi chạy Image Captioning*, và *Cách huấn luyện thích nghi sang một domain khác*.
