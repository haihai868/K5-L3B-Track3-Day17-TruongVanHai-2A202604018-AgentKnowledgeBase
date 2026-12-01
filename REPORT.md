# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trương Văn Hải · **MSSV:** 2A202604018 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.1-flash-lite-preview`

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng & cộng token từ thread song song:** Mọi hệ thống (`closed_book`, `flat`, `agentic`, `wiki`, `graph`, `hybrid`) đều gọi chung `kb/llm.py` (`chat()`, `generate()`, cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`), nên chỉ khác nhau ở **ngữ cảnh đầu vào** (`context`). Khi chạy song song qua `llm.imap()` (`ThreadPoolExecutor`), mỗi thread dùng biến cục bộ `threading.local()` (`_local.usage`); khi worker xong, hàm `run()` gọi `reset_usage()` và cộng dồn an toàn vào `parent` dưới `_lock` qua `_merge()`. Cache theo hash nội dung (`out/cache/llm_cache.jsonl`) vẫn phát lại `sec` gốc khi cache hit để latency giữ tính so sánh.
2. **Metadata của một trang trong `data/raw/` và nơi sử dụng:** Header YAML gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. Trong đó `links` và `next` dùng trong `tool_follow_links` của **Part 3 (Agentic RAG)** và tạo cạnh `LINKS_TO`/`NEXT` ở **Part 5 (Knowledge Graph)**; `symbols` (tên API tách từ anchor `#Chart_expand` → `Chart.expand`) tạo cạnh `MENTIONS` và `MEMBER_OF` ở **Part 5**; `section` dùng để phân nhóm khám phá ở **Part 1**, lọc cặp near-duplicate khác section ở **Part 4**, và tạo nút `Section` / cạnh `IN_SECTION` ở **Part 5**.
3. **Các loại câu hỏi trong `data/questions.json`:** 25 câu thuộc 6 nhóm: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán ban đầu: `flat` RAG dễ thua ở `conflict` (q11, có thể chọn nhầm 1 phía nếu top-k thiếu trang đối lập), `aggregation` (q07, dễ thiếu một phần thông tin nếu rải nhiều chunk), và `multi_hop` / `cross_component` nếu các mảnh thông tin nằm cách xa nhau.

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng** | **110** |

- **Trang dài nhất / ngắn nhất:** `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự).
- **Số cặp gần trùng (Jaccard shingle 5 từ ≥ 0,5, khác section):** **16** cặp (chủ yếu giữa `timeline-react-*` và `timeline-js-*`, ví dụ `graph-nexus-timeline-react-accessibility` ↔ `graph-nexus-timeline-js-accessibility`).
- **Top symbol phổ biến nhất (số trang nhắc tới):** `Chart.load` (12), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` (6), `Chart.merge` (6), `Chart.options` (6), `Chart.setProperties` (6), `Graph.neighbours` (6).
- **Nhận xét:** Corpus gây khó cho chunk-level retrieval vì: (1) có **16 trang gần trùng** giữa `timeline-js` và `timeline-react` dễ chiếm hết top-k của cùng một trang thực thể; (2) nhiều khái niệm (như `map mode`, `3D view`, `PDF export`) rải thông tin qua cả `basics`/`features`, `about/security`, và `integrations`; (3) tồn tại **mâu thuẫn trực tiếp** giữa các trang (ví dụ yêu cầu thư viện bên thứ ba của PDF export hay Leaflet).

## 2. Chunking, BM25, flat RAG

So sánh `fixed_chunks` (499 chunk, median 1200 ký tự) và `heading_chunks` (808 chunk, median 386 ký tự) với `k=6` trên tập 23 câu có gold page (trích 8 câu tiêu biểu và trung bình toàn tập):

| Câu hỏi | Gold page | `fixed` top-6 recall | `heading` top-6 recall |
|---|---|---:|---:|
| `q01` (`single_hop`) | `graph-nexus-integrations-webgl` | 1.00 | 1.00 |
| `q04` (`single_hop`) | `graph-nexus-basics-combos`, `layout-basics` | 1.00 | 1.00 |
| `q09` (`cross_component`) | `map-mode`, `combos` | 0.50 | 0.50 |
| `q10` (`cross_component`) | `3d-view`, `map-mode` | 0.50 | 0.50 |
| `q11` (`conflict`) | `pdf-export`, `about-security`, `third-party-libraries` | 0.67 | **1.00** |
| `q14` (`cross_component`) | `timeline-react-migration`, `timeline-js-migration` | 1.00 | 1.00 |
| `q18` (`multi_hop`) | `about-deprecation-process`, `installing-upgrading` | 0.50 | 0.50 |
| `q23` (`multi_hop`) | `about-performance`, `combos`, `layout-basics` | 1.00 | 1.00 |
| **TB toàn bộ 23 câu** | — | **92.0%** (0.9203) | **93.5%** (0.9348) |

`heading_chunks` nhỉnh hơn ở `q11` (đưa đủ cả 3 trang mâu thuẫn vào top-6 thay vì 2/3 như `fixed`). **Breadcrumb** (`Title > H2 > H3`) gắn lại tên tính năng/trang gốc vào từng mục con nhỏ (tránh chunk ngắn như `## Dependencies` bị mất ngữ cảnh đối tượng khi chấm điểm BM25), còn **`tokenize()` tách `camelCase` và `dotted.names`** (`GraphNexus.webGLSupport` → `graph`, `nexus`, `web`, `gl`, `support`, ...) giúp khớp cả khi câu hỏi viết bằng từ tự nhiên ("WebGL support") lẫn khi viết đúng tên hàm API.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (`single_hop`) | 1 | `answer` (`sufficient=True`) | Judge xác nhận đủ ngữ cảnh ngay bước 1 |
| `q07` (`aggregation`) | 4 | `follow_links(graph-centrality)` → `search("Nexus graph centrality measures directed")` → `open_page(graph-centrality)` → `answer` | Đủ ngữ cảnh sau khi mở toàn trang (`sufficient=True`) |
| `q24` (`unanswerable`) | 3 | `search("...commercial license pricing")` → `search("...contact sales pricing")` → `search("...commercial license pricing")` (`added=0`) | Bị kẹt (`added == 0`), dừng an toàn (`sufficient=False`) |
| `q25` (`unanswerable`) | 4 | 4 lượt `search(...)` về Svelte integration | Chạm giới hạn `max_steps=4` (`sufficient=False`) |

**Chi phí so với `flat`:** Trung bình `agentic` tốn **2.4 lượt gọi LLM/câu** (so với **1.0** của `flat`, tức thêm **1.4 lượt gọi fast-tier/câu**), tiêu thụ **2.252 input / 142 output token** (gấp **2.1×** input và **2.2×** output so với `flat`: 1.057 / 66), chi phí **\$0.000282/câu** so với **\$0.000131/câu** (2.15×), và latency tăng mạnh (56.00s vs 3.37s) do vòng lặp tuần tự và rate-limit retry. Bù lại, `agentic` cải thiện `q07` từ 0.5 lên 1.0 nhờ tự mở toàn trang `open_page`.

## 4. Compiled wiki

- **Dòng `CONFLICT:` tiêu biểu từ `data/wiki/_lint.md` (tổng 21 dòng trong `_lint.md`):**
  - `dependencies-security`: `CONFLICT: PDF export has no external dependencies and is built into Nexus [graph-nexus-features-pdf-export] vs Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security, graph-nexus-integrations-third-party-libraries].`
  - `export`: `CONFLICT: PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries] vs PDF export has no external dependencies and is built into Nexus [graph-nexus-features-pdf-export].`
- **Kiểm chứng trên trang gốc (`data/raw/`):**
  - [graph-nexus-features-pdf-export.md](data/raw/graph-nexus-features-pdf-export.md) mục `## Dependencies` ghi rõ: *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*
  - [graph-nexus-integrations-third-party-libraries.md](data/raw/graph-nexus-integrations-third-party-libraries.md) mục `## Runtime dependencies` và [graph-nexus-about-security.md](data/raw/graph-nexus-about-security.md) chú thích `*` đều ghi rõ: *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."* → Mâu thuẫn có thật 100% trong corpus.
- **Chi phí index wiki:** Bước `compile_topic` ghi trong `out/index_costs.json` tốn **22 lượt gọi strong**, **46.985 input / 27.228 output token** (**\$0.0156**, 77.0s). Cộng thêm bước `page_notes` chạy trước đó (đọc từ cache 110/110 trang): **110 lượt fast**, **136.573 input / 18.825 output token** (**\$0.0212**). Tổng chi phí lập chỉ mục wiki thực tế là **132 lượt gọi**, **183.558 in / 46.053 out token**, **\$0.0368**.

## 5. Knowledge graph

Đồ thị `out/graph.json` có **654 node** và **2.431 cạnh**:

| Node / Quan hệ | Số lượng | Lớp |
|---|---:|---|
| `Symbol` (266), `Page` (110), `Object` (11), `Section` (11) | 398 | Deterministic (schema) |
| `Option` (82), `Feature` (60), `Method` (27), `Component` (25), `Library` (23), `Value` (19), `Event` (10), `Mode` (10) | 256 | LLM (entity mới) |
| `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1.242 | `deterministic` |
| `CONFIGURED_BY` (128), `PART_OF` (114), `REQUIRES` (58), `DEFAULT_IS` (25), `ALTERNATIVE_TO` (11), `INCOMPATIBLE_WITH` (5), `REPLACED_BY` (4), `IGNORES` (3) | 348 | `llm` |
| `MENTIONED_IN` (489), `RELATED` (352) | 841 | `derived` |

- **Tỉ lệ triple bị loại (kiểm tra trên 352 triple thô trích từ 110 trang):** sai ontology = **0.0%** (0/352), sai evidence = **1.14%** (4/352), chấp nhận = **348/352** (98.86%).
- **3 triple hữu ích nhất:**
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode` (`graph-nexus-features-3d-view`, *"Map mode is always 2D: `view3d` is ignored while a map is shown."*)
  2. `map mode -[REQUIRES]-> Leaflet` (`graph-nexus-basics-map-mode`, *"To support map mode, you need to load Leaflet.js into the page before showing the map."*)
  3. `priority -[IGNORES]-> Nexus Timeline 2.0` (`graph-nexus-timeline-react-migration`, *"the priority option of entityType remains in the API for file format compatibility but it doesn't have any effect."*)
- **1 triple sai lọt qua bộ lọc và lý do lọt:** `Supplier network -[PART_OF]-> Organic` (`examples-suppliernetwork`, evidence: *"Organic Hierarchy Sequential Radial Lens Structural Tweak"*). Lọt lưới vì `PART_OF` nằm trong `RELATIONS`, tên thực thể không rỗng, và chuỗi trích dẫn xuất hiện nguyên văn trên trang (`evidence_ok == True`), dù về ngữ nghĩa ví dụ *dùng* layout Organic chứ không phải một bộ phận *thuộc về* Organic.

## 6. GraphRAG

- **Phân tích `q11` ("Does PDF export in Nexus require any third-party library?"):**
  - `flat` (top-6) truy hồi đủ cả 3 trang gold (`third-party-libraries`, `about-security`, `pdf-export`) → recall 100%, nhưng model trả lời nghiêng về một phía (chỉ nói cần PDFKit) nên đạt **0.5**.
  - `graph` khởi phát từ các seed `ent:pdf export`, `ent:library`, `ent:export`, `ent:nexus` cùng 3 trang BM25; các trang lọt vào top-6 của `textualize()` là `graph-nexus`, `graph-nexus-features-pdf-export`, `graph-nexus-integrations-angular-reference`, `graph-nexus-features-chart-export`, `graph-nexus-installing-using-graph-nexus-with-angular`, `graph-nexus-about-security` (recall **67%**). Lý do `third-party-libraries` bị đẩy khỏi top-6 dù là seed: các seed chung chung như `ent:nexus` kéo theo nhiều cạnh/trang nhiễu về Angular, khiến điểm đếm fact của các trang phụ vượt lên.
- **Thử bỏ hub cut-off (`HUB_DEGREE=40` → không giới hạn) trên `q11`:** Subgraph phình từ **156 node / 388 cạnh** lên **241 node / 607 cạnh** (+54% node, +56% cạnh). Số node tăng mạnh làm tăng nhiễu ứng viên; may mắn bảng xếp hạng fact theo số lượng trích dẫn vẫn giữ được 2/3 trang gold, nhưng với ngân sách `MAX_FACTS=40` việc giữ `HUB_DEGREE=40` rất cần thiết để tránh cạnh rác từ các thực thể hub (như `Graph Nexus` hay `chart`) chiếm chỗ của bằng chứng chuyên biệt.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu, `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.1-flash-lite-preview`, judge cùng model):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 38% | 0% | 5.97 | 1.0 | 41 / 79 | 0.0000 | 0 |
| flat | 96% | 93% | 3.37 | 1.0 | 1057 / 66 | 0.0001 | 0 |
| agentic | 98% | 92% | 56.00 | 2.4 | 2252 / 142 | 0.0003 | 0 |
| wiki | 66% | 99% | 1.07 | 1.0 | 2351 / 48 | 0.0003 | 0 |
| graph | 72% | 78% | 5.93 | 1.0 | 2633 / 46 | 0.0003 | 0 |
| hybrid | 82% | 96% | 4.76 | 1.0 | 2788 / 50 | 0.0003 | 0 |

**Accuracy theo loại câu (`out/benchmark.md`):**

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 25% | 75% | 100% | 75% | 50% | 75% |
| conflict (n=1) | 0% | 50% | 50% | 100% | 50% | 50% |
| cross_component (n=3) | 17% | 100% | 100% | 50% | 67% | 67% |
| multi_hop (n=4) | 50% | 100% | 100% | 75% | 50% | 75% |
| single_hop (n=13) | 42% | 100% | 100% | 58% | 81% | 88% |
| unanswerable (n=2) | 50% | 100% | 100% | 100% | 100% | 100% |

**Chi phí index một lần (`out/benchmark.md`):** `wiki` (22 calls compile): 46.985 / 27.228 tokens, 77.0s, \$0.0156 (cộng 110 calls `page_notes`: tổng \$0.0368); `graph` (110 calls): 121.051 / 27.169 tokens, 143.6s, \$0.023.

1. **Hệ thống thắng ở từng loại câu:**
   - **`agentic` thắng chung cuộc (98%)** và dẫn đầu `aggregation` (100%): ở `q07`, `agentic` tự gọi `open_page` để đọc toàn trang `graph-centrality`, tìm đủ cả `Betweenness`, `PageRank` và `EigenCentrality` (1.0 vs 0.5 của `flat`).
   - **`flat` đạt 96% (100% ở `single_hop`, `multi_hop`, `cross_component`, `unanswerable`)** với chi phí rẻ nhất (\$0.000131/câu): các câu hỏi kỹ thuật có tên API/tính năng rõ giúp BM25 + `heading_chunks` kéo thẳng đoạn văn chuẩn xác.
   - **`wiki` thắng tuyệt đối ở `conflict` (100%, `q11`):** vì quá trình biên dịch đã đối chiếu liên trang và sinh sẵn mục `Conflicts and caveats`, trong khi `flat`, `agentic`, `graph`, `hybrid` đều chỉ đạt 0.5 (thiên về 1 phía).
2. **Gold-page recall có giải thích được accuracy không?** Không hoàn toàn. Hai hiện tượng "recall cao nhưng vẫn sai" nổi bật trong số liệu:
   - **`wiki` có recall cao nhất (99%) nhưng accuracy thấp (66%):** ở `q03` (`recall=1.0`, `score=0.0`), trang wiki `Layouts` không giữ chi tiết giá trị mặc định `organic`, nên model từ chối trả lời (*"The documentation does not cover this"*). Tóm tắt lúc index đã làm mất chi tiết cấp câu.
   - **`hybrid` có recall 96% nhưng accuracy 82% (thua `flat` 96%):** ở `q13` và `q17` (`recall=1.0`, `score=0.0`), dù chunk gốc của `flat` đã nằm ở cuối ngữ cảnh, 40 dòng triple + 6 chunk của `graph` đi trước (~2.788 token) gây loãng ngữ cảnh với model nhỏ `gemini-3.5-flash-lite`, khiến model bỏ sót thông tin và chọn từ chối.
3. **Điểm hoà vốn & khoảng tin cậy bootstrap (95%, 1000 lần lấy mẫu lại trên 25 câu):**
   - **Điểm hoà vốn:** Vì `wiki` (\$0.000254/câu), `graph` (\$0.000282/câu) và `hybrid` (\$0.000298/câu) đều có **chi phí mỗi câu hỏi cao hơn `flat` (\$0.000131/câu)** (do prompt chứa thêm các fact hoặc trang wiki tổng hợp dài hơn top-6 chunk của `flat`: ~2.350–2.788 vs 1.057 token vào), nên **không bao giờ hoà vốn về chi phí token** so với `flat`. Ngay cả nếu so riêng chi phí index graph (\$0.023) với chênh lệch chi phí giữa `agentic` và `graph` (\$0.000282 − \$0.000282 ≈ \$0), hay wiki (tổng \$0.0368) vs `agentic` (\$0.000028/câu tiết kiệm), cần tới ~1.314 câu mới bù được index wiki mà accuracy của `wiki` lại kém `agentic` tới 32 điểm %.
   - **Bootstrap 95% CI:** `agentic − flat` = +2.0% (`[+0.0%, +6.0%]`, chứa 0 → chưa đủ bằng chứng tách biệt rõ); `flat − hybrid` = +14.0% (`[+2.0%, +28.0%]`), `flat − graph` = +24.0% (`[+8.0%, +40.0%]`), `flat − wiki` = +30.0% (`[+12.0%, +50.0%]`) đều không chứa 0 → trên cấu hình model Flash-Lite này, `flat` vượt trội có ý nghĩa thống kê so với `wiki`, `graph` và `hybrid`.
4. **Kiểm tra tay 5 câu với LLM judge:**
   - `wiki | q11` (judge 1.0): Đồng ý (1.0) — nêu đủ cả 2 phía mâu thuẫn + citation.
   - `flat | q11` (judge 0.5): Đồng ý (0.5) — chỉ nêu PDFKit, bỏ sót trang không phụ thuộc.
   - `flat | q07` (judge 0.5): Đồng ý (0.5) — đúng PageRank & EigenCentrality, thiếu Betweenness.
   - `wiki | q03` (judge 0.0): Đồng ý (0.0) — trả lời không có thông tin dù đáp án là `organic`.
   - `closed_book | q04` (judge 1.0): **Không đồng ý** (đúng ra 0.5) — `closed_book` đoán là *"circle (radial layout)"* (và gọi tên KeyLines/ReGraph từ dữ liệu pretrain) chứ không nói đúng tên `lens` trong tài liệu Graph Nexus, nhưng judge cùng họ vẫn chấm 1.0.
   - **Tỉ lệ đồng ý:** **4/5 (80%)**. Khi judge dùng cùng model với generator (`gemini-3.5-flash-lite`), có nguy cơ thiên lệch tự ưu tiên văn phong/câu trả lời của chính mình, nương tay với câu trả lời đoán gần đúng từ pretraining (`closed_book q04`), hoặc ưu tiên câu trả lời dài dòng (như `agentic`).
- **Giới hạn của kết quả:** Cỡ mẫu nhỏ (25 câu, đặc biệt `conflict` chỉ có n=1, `aggregation` n=2); mỗi hệ thống chạy 1 lần; dùng model nhẹ `gemini-3.5-flash-lite` nên nhạy cảm với nhiễu ngữ cảnh dài (`hybrid`/`graph`); giá token là giá tham khảo Flash-Lite (\$0.10/\$0.40 per 1M); latency đo thực tế bị ảnh hưởng bởi backoff retry 429/503 của Free Tier.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG dùng `heading_chunks` + BM25 (kèm RRF/embedding khi cần), kết hợp nâng cấp `agentic` cho các truy vấn phức tạp** vì trên benchmark 25 câu, `flat` đạt **96% accuracy** với chi phí rẻ nhất (**\$0.000131/câu**, 1 lượt LLM, 3.37s) và không tốn chi phí lập chỉ mục LLM. `agentic` đẩy accuracy lên **98%** (thắng `aggregation` 100% nhờ `open_page`) nhưng tốn gấp đôi token và chậm hơn nhiều, nên chỉ nên kích hoạt khi hệ thống phát hiện câu hỏi đa phần hoặc cần đọc trọn trang. Trong khi đó, `wiki` (66%) làm rơi chi tiết API khi tóm tắt còn `graph` (72%) tốn chi phí index và dễ gây nhiễu với model nhỏ; chỉ nên dùng quy trình đối chiếu kiểu `wiki` làm công cụ **lint phát hiện mâu thuẫn tài liệu định kỳ** (như phát hiện lỗi `CONFLICT` ở `q11`) thay vì thay thế hoàn toàn RAG lúc truy vấn."*
