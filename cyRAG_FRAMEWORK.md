# cyRAG — Mimicry Attack & GraphRAG+LLM Defense cho Provenance IDS

Tài liệu tổng hợp toàn bộ framework: **(1)** cách tấn công mimicry làm các detector
node-level (kairos / orthrus / magic / threatrace) bỏ sót attack, **(2)** giả thuyết
**B1** làm cầu nối, và **(3)** cơ chế phòng thủ **GraphRAG + LLM (Gemini)** khôi phục
lại những node bị giấu.

> Mọi thành phần là **model-agnostic** (chỉ đọc artifact `results.pth` + graph), **không
> phá hash pipeline** (knob/CLI/env, không thêm `TASK_ARGS`), và **không rò rỉ nhãn test**.

---

## 0. Bối cảnh & câu hỏi nghiên cứu

PIDSMaker huấn luyện các detector bất thường trên **đồ thị provenance** (process / file /
netflow là node; system-call là cạnh có nhãn `EVENT_*` và timestamp). Câu hỏi:

> Một kẻ tấn công có thể thêm hành vi *trông benign* quanh node độc hại để kéo điểm bất
> thường xuống dưới ngưỡng (**mimicry**) khiến detector bỏ sót. Liệu một bộ phòng thủ
> **RAG + LLM** suy luận trên *ngữ cảnh nhân-quả* có bắt lại được attack đó không?

cyRAG hiện thực hóa cả attack lẫn defense để trả lời câu hỏi này một cách định lượng.

---

## 1. Detector chấm điểm thế nào (nền tảng quyết định mọi thứ)

Điểm bất thường của một node = **MAX** loss trên các cạnh kề
(`detection/evaluation_methods/evaluation_utils.reduce_losses_to_score` → `np.max` cho
kairos/orthrus/threatrace; magic dùng node-reconstruction), với `use_dst_node_loss=True`
nên **mỗi cạnh được tính loss cho CẢ hai đầu**.

- **kairos**: decoder `predict_edge_type` (CE dự đoán loại cạnh từ embedding 2 đầu) + MAX.
- **orthrus**: node-embedding reconstruction + MAX + kmeans top-K.
- **magic**: masked graph autoencoder (GAT) reconstruction.
- **threatrace**: GraphSAGE phân loại node-type + MAX.

`results.pth`: `dict[int node_id] -> {score, y_true, y_hat, is_seen, tw_with_max_loss}`.

**Hệ quả cho attack**: để hạ một điểm lấy-MAX, phải hạ **chính cạnh độc hại tệ nhất**
— không thể chỉ "cộng thêm cạnh benign trung bình". Và cạnh thêm vào nếu loss cao sẽ
**làm tăng** MAX (phản tác dụng). Đây là ràng buộc cốt lõi định hình thiết kế attack.

---

## 2. Mimicry attack

Code: `pidsmaker/attacks/` (knob duy nhất `construction.mimicry_edge_num`):
`0` = off · `>0` = **scatter** · `<0` = **targeted (adaptive)**.

```
attacks/
├── __init__.py          generate_attack_edges(cfg) — dispatch theo dấu knob
├── _common.py           possible_structure, get_uuid2nids2type, obtain_all_files, save_mimicry_nodes
├── mimicry_scatter.py   biến thể >0 (augmentation, upstream)
├── mimicry_targeted.py  biến thể <0 (evasion adaptive — đóng góp chính)
└── evaluate.py          đo evasion + kiểm B1 (python -m pidsmaker.attacks.evaluate)
```

Sự kiện camouflage được **chèn ở mức event trong graph construction**
(`build_default_graphs.gen_edge_fused_tw`), timestamp nằm trong cửa sổ attack → đồng cư
với attack thật trong cùng time-window graph; áp dụng cho mọi detector vì chèn *upstream*.

Định dạng event tuple (đồng bộ toàn repo):
`(src_uuid, str(src_id), operation, dst_uuid, str(dst_id), event_uuid, time_ns, 0)`.

### 2.1 Scatter (`mimicry_edge_num > 0`) — augmentation (code gốc upstream)
Rải N cạnh benign lên **các process con cháu ngẫu nhiên** của attack rồi **đăng ký các
node đó làm ground-truth độc hại** (`save_mimicry_nodes` + `utils/labelling.py` nạp khi `>0`).
Đây là **data augmentation cho robustness**, KHÔNG phải evasion: thực nghiệm cho thấy nó
chủ yếu bơm thêm decoy điểm-cao (false positive), không giấu được attack gốc.

### 2.2 Targeted adaptive (`mimicry_edge_num < 0`) — evasion (đóng góp chính)
Threat model: white-box-trên-nhãn (kẻ tấn công biết tiến trình độc của *chính nó* — hợp lý
vì nó điều khiển chúng) — Goyal NDSS'23 / Mukherjee USENIX'23. Chỉ **thêm** cạnh benign,
**không xóa** hành vi độc, **không làm bẩn GT** (evasion đo trên tập attack gốc cố định A).

Thuật toán (`mimicry_targeted.generate`):
1. **Hồ sơ benign**: truy vấn `GROUP BY` tần suất trên `event_table` để lấy **các endpoint
   benign phổ biến nhất** (file + subject). Phổ biến ⇒ model đã học kỹ ⇒ **loss thấp** ⇒
   không làm tăng MAX (chống phản tác dụng).
2. **Ngụy trang theo từng loại GT node** (`k = |mimicry_edge_num|` nhóm/node):
   - SUBJECT độc ← gắn file benign phổ biến qua OPEN/READ/WRITE;
   - FILE độc ← gắn subject benign phổ biến đọc/ghi nó;
   - NETFLOW độc ← gắn subject benign phổ biến kết nối (nếu rel2id có op netflow).
3. Timestamp trải đều trong cửa sổ; seed cố định → tái lập.

**Vì sao hạ được điểm (2 kênh):**
- *Kênh A — cộng dồn*: dưới MAX là vô tác dụng (đã chọn endpoint phổ biến để không tăng MAX).
- *Kênh B — dịch biểu diễn*: cạnh benign cập nhật TGN-memory / đẩy hàng xóm độc ra khỏi cửa
  sổ `tgn_neighbor_size` / pha loãng embedding gộp (GAT) về benign → **loss của chính cạnh
  độc giảm** → MAX giảm → evasion. Cạnh độc thường là syscall *bình thường* (READ/WRITE/EXEC);
  chúng bị flag vì *ngữ cảnh* bất thường, nên khi embedding bị kéo về benign thì loss của
  chúng giảm. orthrus/magic (gộp hàng xóm) dễ evade hơn kairos/threatrace.

### 2.3 Đo evasion & kiểm B1 — `attacks/evaluate.py`
`python -m pidsmaker.attacks.evaluate <model> <dataset> --construction.mimicry_edge_num=-30`
So **clean(0) vs attacked(N)** trên A cố định, **gated 2 tầng**:
- **STAGE 1 — tiền đề evasion**: AUC(A vs benign) + recall@1%FPR + percentile, clean vs attack.
  Evasion := detectability tụt rõ. Nếu KHÔNG → B1 *không kiểm chứng được* trên data này (báo rõ).
- **STAGE 1b**: tách evasion theo loại node (subject/file/netflow) — tránh A bị pha loãng.
- **STAGE 2 — B1 head-to-head**: chỉ có nghĩa khi đã evasion. So lens `detector_score` (đã bị
  giả) với lens `causal` (on_net_path...) clean vs attack. B1 := score-lens suy giảm trong khi
  causal-lens vẫn giữ.

**Cảnh báo trung thực**: causal-lens `on_net_path` *bất biến* trước attack file-only ⇒ nếu chỉ
dùng nó, "causal vẫn giữ" một phần là **đúng do thiết kế attack**. Một adversary thêm netflow
benign có thể làm lệch cả nó. Vì vậy bằng chứng B1 mạnh cần **đối thủ causal-aware**.

---

## 3. Cầu nối: giả thuyết B1

> **B1**: mimicry giả được *điểm/embedding proximity* nhưng KHÔNG giả được *vai trò nhân-quả
> + ngữ nghĩa hành vi* của node. Một lens nhân-quả/ngữ nghĩa vẫn flag được node đã evade.

Nếu B1 đúng ⇒ một bộ phòng thủ suy luận trên **backbone nhân-quả đa-hop** (thứ mimicry chỉ
thêm *lá* benign quanh nó nhưng không đổi được) sẽ khôi phục được attack. cyRAG defense chính
là hiện thực mạnh của lens đó bằng **GraphRAG + LLM**.

---

## 4. Phòng thủ cyRAG — GraphRAG + LLM

Code: `pidsmaker/defense/` (chi tiết hợp đồng dữ liệu I/O xem `pidsmaker/defense/ARCHITECTURE.md`).
Chạy:
```
python -m pidsmaker.defense.run <model> <dataset> --construction.mimicry_edge_num=-30
```

### 4.1 Luồng 6 bước (mỗi run bị tấn công)
```
results.pth(clean,mim) + graphs(mim)
  → candidates.select_candidates   (alerts ∪ lọc nhân-quả rẻ; cap top-M)            [recall]
  → context.WindowGraph            (subgraph nhân-quả + motif + summary text)
  → kb.retriever.GraphRAG          (seed motif/entity/vector → duyệt KG → evidence)
  → llm.adjudicate (Gemini/ADC)    (verdict JSON: malicious/benign + technique + lý do)
  → fusion.fuse                    (gộp detector + LLM; detector-positive luôn giữ)  [precision]
  → evaluate.build_summary         (recall@A: clean vs mimicry vs mimicry+defense)
```
Triết lý: **lọc nhân-quả = recall**, **LLM = precision**. Cùng nhau khôi phục cái mimicry giấu.

### 4.2 Vì sao **GraphRAG** (không flat-RAG, không lib MS GraphRAG)
- Dữ liệu *vốn là graph*; tín hiệu phân biệt là **backbone nhân-quả đa-hop** — đúng cái B1 nói
  mimicry không giả được. Graph-retrieval bám backbone ⇒ **bền trước camouflage**.
- Flat-RAG gộp node thành 1 blob text → bị các op benign attack thêm vào *làm loãng* vector →
  trôi về benign ⇒ **RAG cũng bị evade**.
- Không dùng `graphrag` của Microsoft (dựng KG từ *text corpus* + community summary — lệch bài
  toán, nặng, khó kiểm soát rò rỉ). Tự xây nhẹ bằng `networkx` + numpy + `google-genai`.

### 4.3 Context & Motif (`context.py`)
Với mỗi candidate, dựng **subgraph nhân-quả time-respecting** (tái dùng `build_time_dag` của
`attacks/evaluate.py`) và quét **motif** — chính là backbone mimicry-robust:
`write_then_exec`, `exec_from_world_writable`, `bridges_inbound_outbound_netflow`,
`net_facing_proc_writes_files`, `outbound_to_public_ip`, `file_fanout`. Kèm `summary` (text:
node + chuỗi event + ancestor/descendant + đặc trưng nhân-quả + motif) làm khóa truy hồi + bằng
chứng cho LLM. (Dùng `node_type` từ attr, không phụ thuộc prefix trong `label`.)

### 4.4 Knowledge Base = Knowledge Graph có kiểu (`kb/`)
Build offline 1 lần (`kb/build_kg.py` → `artifacts/defense/kb/<dataset>/kb.json + embeddings.npy`).
Node kinds:
- **`BenignProfile`** (giá trị cốt lõi, env-specific) — `kb/benign_profile.py` mine từ **CHỈ graph
  ngày benign train/val**: mỗi process bình thường mở/ghi gì, port nào, sinh process con nào…
  → để LLM phán "lệch baseline". (LLM tổng quát KHÔNG có tri thức môi trường này.)
- **`Technique`** — subset MITRE ATT&CK generic (`kb/data/mitre_subset.json`).
- **`Behavior`** (= motif, `kb/data/behaviors.json`) + **`Indicator`** (path/port/ip generic,
  `kb/data/indicators.json`).
Cạnh: `Behavior-EXHIBITS→Technique`, `Behavior-INDICATED_BY→Indicator`, `Technique-SUBTECHNIQUE_OF→Technique`.

**Chống rò rỉ (assert trong code)**: KB chỉ từ benign train/val + MITRE generic; **không bao giờ**
nạp `Ground_Truth/*` hay node trong cửa sổ attack; LLM **không bao giờ** thấy `y_true`.

### 4.5 Truy hồi GraphRAG (`kb/retriever.py`)
Seed = (motif→Behavior) ∪ (entity-linking: path/ip/process khớp Indicator + BenignProfile của
process đó) ∪ (vector top-k tùy chọn) → **duyệt KG ≤2 hop** → gom Technique/Indicator + **profile
benign để đối chiếu**. Trả `evidence_text`. Chạy được **kể cả khi không có embedding** (motif +
entity + traversal vẫn đủ).

### 4.6 LLM — Gemini Cloud qua Application Default Credentials (`llm.py`)
SDK `google-genai` chế độ Vertex: `genai.Client(vertexai=True, project, location)` → **tự dùng
ADC**, không hardcode key. Verdict JSON ép-schema:
`{label, confidence, mapped_technique, contradicted_benign_profile, key_evidence, rationale}`.
Có **cache đĩa** (theo `model+kb_version+prompt`), **retry**, và **degrade an toàn** (LLM lỗi →
rơi về điểm causal/motif để pipeline vẫn xong). System prompt yêu cầu coi trọng motif nhân-quả &
đối chiếu benign profile hơn số đếm cạnh (đề phòng camouflage).

### 4.7 Fusion & Evaluation (`fusion.py`, `evaluate.py`)
- `fuse`: giữ mọi detector-positive; thêm malicious nếu LLM khẳng định (confidence ≥ ngưỡng) hoặc
  (khi không LLM) nếu có motif nghiêm trọng/on_net_path → `source ∈ {detector, llm_recovered,
  causal_recovered, none}`. Defense chỉ **THÊM** recall, không bỏ alert của detector.
- `build_summary`: precision/recall/F1/MCC + **recall@A** cho 3 chế độ `clean | mimicry |
  mimicry+defense` + đếm recovered TP/FP → `defense_summary_<mode>.json`. Số chốt: recall@A có
  hồi phục về mức clean không.

### 4.8 Ablation (env, `config.py`) — để bằng chứng "công tâm"
- `graphrag_llm` (mặc định): full.
- `CYRAG_USE_RAG=0` → **llm_no_rag**: đo đóng góp của RAG.
- `CYRAG_USE_LLM=0` → **causal_only**: baseline không-LLM mà LLM phải vượt.
- (đề xuất bổ sung) flat-RAG để định lượng GraphRAG > flat-RAG.

---

## 5. Quy trình end-to-end

```bash
# (A) HOST: ADC + project (1 lần)
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=<project-id>          # bật Vertex AI API
docker compose -f compose-pidsmaker.yml up -d --build   # image đã thêm google-genai + mount ADC

# (B) Trong container — chạy detector sạch + bị tấn công (sinh results.pth cho cả hai)
python -m pidsmaker.main orthrus CADETS_E3                                  # clean (=0)
python -m pidsmaker.main orthrus CADETS_E3 --construction.mimicry_edge_num=-30   # attacked

# (C) Đo attack có evasion không (điều kiện cần để defense có ý nghĩa)
python -m pidsmaker.attacks.evaluate orthrus CADETS_E3 --construction.mimicry_edge_num=-30

# (D) Chạy defense (+ ablation)
python -m pidsmaker.defense.run orthrus CADETS_E3 --construction.mimicry_edge_num=-30
CYRAG_USE_LLM=0 python -m pidsmaker.defense.run orthrus CADETS_E3 --construction.mimicry_edge_num=-30
CYRAG_USE_RAG=0 python -m pidsmaker.defense.run orthrus CADETS_E3 --construction.mimicry_edge_num=-30
```
Logic gating: nếu (C) báo **EVASION=NO** thì defense không có gì để cứu → tăng `|N|`/đổi model.

---

## 6. Bản đồ code

| Lớp | File |
|-----|------|
| Attack | `pidsmaker/attacks/{__init__,_common,mimicry_scatter,mimicry_targeted,evaluate}.py` ; knob `construction.mimicry_edge_num` |
| Defense — pipeline | `pidsmaker/defense/{run,candidates,context,fusion,evaluate,config}.py` |
| Defense — GraphRAG KB | `pidsmaker/defense/kb/{build_kg,benign_profile,mitre,embedder,retriever}.py` + `kb/data/{mitre_subset,behaviors,indicators}.json` |
| Hợp đồng dữ liệu I/O | `pidsmaker/defense/ARCHITECTURE.md` |
| Hạ tầng | `compose-pidsmaker.yml` (mount ADC + env `GOOGLE_*`), `Dockerfile` (`google-genai`) |

---

## 7. Trạng thái kiểm thử & giới hạn trung thực

- **Đã verify trên host bằng code thật** (chỉ stub `psycopg2`+`yacs` vốn không nằm trong đường
  test): py_compile toàn bộ; AST cross-module 36/36 resolve; **e2e logic 20/20** (motif, candidate,
  GraphRAG→MITRE+indicator, fusion recover, recall@A 1.0→0.0→1.0, leakage-guard, parser). Một bug
  logic thật đã được test bắt & sửa (node `kind` của indicator bị `**attrs` ghi đè).
- **Phần cần DB Postgres + Gemini chạy trong container** (host không có psycopg2/ADC) — đó là ranh
  giới runtime, không phải lỗ hổng logic.
- **Hiệu lực attack & B1 là câu hỏi thực nghiệm**: đến khi chạy thực, không khẳng định trước mức
  evasion. Defense chỉ chứng minh được giá trị khi tồn tại evasion regime (Stage-1 = YES).
- **Tránh vòng lặp logic B1**: KB không rò rỉ nhãn; cần ablation + (lý tưởng) đối thủ causal-aware
  để bằng chứng "RAG+LLM cứu được" là thật chứ không học tủ.

---
*cyRAG = provenance-native GraphRAG + LLM defense, đặt trên framework PIDSMaker.*
