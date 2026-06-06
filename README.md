# 基于多模态 RAG 的多源异构文档智能问答系统

## RAGAS 评估结果展示

![RAGAS Evaluation Result](assets/images/ragas_evaluation_result.png)

> 当前系统在示例知识库上的 RAGAS-compatible 评估结果表现良好，平均分约 **0.82**。

| 指标 | 分数 | 说明 |
|---|---:|---|
| Faithfulness | 0.75 | 回答与检索上下文的一致性 |
| Answer Relevancy | 0.88 | 回答与用户问题的相关性 |
| Context Precision | 0.76 | 检索上下文的精确性 |
| Context Recall | 0.90 | 相关上下文召回能力 |
| Average Score | 0.82 | 综合平均分 |

---

面向个人知识管理和实习项目展示的轻量级多模态 RAG 系统，支持 PDF、Markdown、TXT、图片 OCR 文本接入，提供文档解析、Chunk 切分、Chroma 向量存储、BM25 稀疏检索、Hybrid Search、Query Rewrite、Prompt 约束、来源引用和 RAGAS 评估入口。

## 技术栈

Python、FastAPI、Streamlit、LangChain、Chroma、FAISS 可选、rank-bm25、pypdf、PaddleOCR 可选、pytesseract、RAGAS、pytest。

## 核心功能

- 多源文档入库：PDF、Markdown、TXT、png、jpg、jpeg、webp。
- 图片 OCR：优先 PaddleOCR，可回退 pytesseract；缺少 OCR 环境时返回清晰错误。
- 元数据管理：`document_id`、`source`、`file_type`、`page`、`chunk_id`、`created_at`。
- 重复文件处理：`sha256(file_content + filename)` 生成稳定 `document_id`，重复上传不会重复入库。
- Hybrid Search：Dense Retrieval + BM25 Retrieval，使用 Reciprocal Rank Fusion 融合并去重。
- 轻量 rerank：基于 query 和 chunk 的关键词重叠提升相关性。
- RAG 问答：Query Rewrite、原 query + rewrite query 联合检索、上下文压缩、来源引用。
- Mock LLM：没有 `OPENAI_API_KEY` 时仍可跑通 `/chat`。
- 评估入口：提供 RAGAS 调用路径；无 API Key 时使用 RAGAS-compatible heuristic 指标兜底。
- 工程能力：向量库持久化、BM25 持久化、日志、异常处理、测试和脚本。

## 系统架构

```text
Upload/API/Streamlit
        |
DocumentService
        |
DocumentLoader -> OCRClient -> TextSplitter -> metadata binding
        |
VectorStore(Chroma/FAISS/local) + BM25Store
        |
HybridRetriever(Dense + BM25 + RRF + rerank)
        |
QueryRewriter -> RAGChain -> OpenAI LLM or Mock LLM
        |
Answer + Sources + Evaluation
```

## 目录结构

```text
mult RAG/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── core/
│   ├── services/
│   └── utils/
├── frontend/
│   └── streamlit_app.py
├── data/
│   ├── uploads/
│   ├── chroma_db/
│   ├── faiss_index/
│   ├── bm25/
│   └── eval/sample_eval_dataset.json
├── scripts/
├── tests/
├── requirements.txt
├── .env.example
├── README.md
└── run.bat
```

## Windows 安装与启动

```bat
cd "C:\Users\HP\Desktop\agent\mult RAG"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python scripts/run_api.py
```

另开一个终端启动前端：

```bat
cd "C:\Users\HP\Desktop\agent\mult RAG"
.venv\Scripts\activate
python scripts/run_streamlit.py
```

也可以直接双击或运行：

```bat
.\run.bat
```

如果你用的是 `cmd.exe`，可以直接运行 `run.bat`；如果你用的是 PowerShell，需要运行 `.\run.bat`。

默认地址：

- FastAPI: http://127.0.0.1:8000
- Streamlit: http://127.0.0.1:8501
- API Docs: http://127.0.0.1:8000/docs

## 配置

复制 `.env.example` 为 `.env` 后按需修改：

```env
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
VECTOR_BACKEND=chroma
EMBEDDING_BACKEND=auto
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
OCR_ENGINE=auto
TESSERACT_CMD=
```

没有 `OPENAI_API_KEY` 时，系统自动使用 Mock LLM。没有可用 sentence-transformers 模型时，embedding 会回退到稳定哈希向量，保证流程可运行。

## API 使用说明

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

上传文件：

```bash
curl -X POST http://127.0.0.1:8000/upload -F "file=@example.pdf"
```

聊天：

```bash
curl -X POST http://127.0.0.1:8000/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"文档讲了什么？\",\"top_k\":5}"
```

文档列表：

```bash
curl http://127.0.0.1:8000/documents
```

删除文档：

```bash
curl -X DELETE http://127.0.0.1:8000/documents/{document_id}
```

运行评估：

```bash
curl -X POST http://127.0.0.1:8000/evaluate
```

## Streamlit 页面

左侧栏负责上传文档、查看已入库文档、删除文档、设置 Top-K 和触发评估。主页面提供聊天问答，回答会展示 `rewritten_query` 和引用来源。

## RAG 流程

1. 上传文档并保存到 `data/uploads`。
2. 解析 PDF、Markdown、TXT 或图片 OCR 文本。
3. 清洗文本，按 `CHUNK_SIZE` 和 `CHUNK_OVERLAP` 切分。
4. 为每个 chunk 绑定 metadata。
5. 写入 Chroma/FAISS/local 向量索引和 BM25 索引。
6. 用户问题先做 Query Rewrite。
7. 使用原 query 和改写 query 联合检索。
8. Dense 和 BM25 结果通过 RRF 融合、去重、rerank。
9. 压缩上下文并生成回答。
10. 返回答案和来源引用。

## Hybrid Search

Dense Retrieval 负责语义召回，BM25 负责关键词精确召回。系统对两路结果执行 Reciprocal Rank Fusion：

```python
score += 1 / (k + rank + 1)
```

融合后按 `chunk_id` 去重，并用关键词重叠做轻量 rerank。

## RAGAS 评估

示例数据在 `data/eval/sample_eval_dataset.json`。运行：

```bat
python scripts/run_eval.py
```

如果已配置 `OPENAI_API_KEY` 且 RAGAS 依赖可用，会尝试调用 RAGAS；否则返回启发式的 `context_precision`、`faithfulness`、`answer_relevancy`、`context_recall`，并在结果里说明原因。

## 测试

```bat
pytest
```

测试覆盖文本解析、chunk 切分、混合检索和 Mock LLM RAG 链路。

## 常见问题

1. `sentence-transformers` 模型下载失败：设置 `EMBEDDING_BACKEND=hash`，系统会使用本地哈希向量兜底。
2. 图片 OCR 失败：安装 Tesseract 并设置 `TESSERACT_CMD`，或安装 PaddleOCR。
3. `faiss-cpu` 安装失败：保持 `VECTOR_BACKEND=chroma` 或改为 `VECTOR_BACKEND=local`。
4. 无 OpenAI Key：系统会使用 Mock LLM，评估会返回启发式指标。


## 未来优化方向

- 引入 cross-encoder reranker。
- 支持表格解析和版面结构解析。
- 支持多用户和权限隔离。
- 增加异步任务队列处理大文件。
- 增加更完整的离线评估集和可视化报表。
