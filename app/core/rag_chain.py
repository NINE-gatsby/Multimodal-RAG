from __future__ import annotations

from typing import Any, Dict, List

from app.config import Settings
from app.core.hybrid_retriever import HybridRetriever
from app.core.query_rewriter import QueryRewriter


RAG_PROMPT = """你是一个严谨的多模态 RAG 知识库问答助手。请只依据【上下文】回答【用户问题】。

回答规则：
1. 先判断上下文是否足以回答；不足时回答“根据当前知识库，我无法确定”。
2. 不要编造上下文之外的事实、数字、政策或公司信息。
3. 回答要直接、简洁、结构化；优先列出步骤、要素或因果关系。
4. 每个关键结论后尽量给出来源引用，格式为 [source: 文件名, page: 页码, chunk_id: xxx]。
5. 如果多个上下文冲突，优先使用与问题关键词重合度最高、标题最相关的上下文。

示例：
用户问题：多模态知识库流程包括什么？
回答：多模态知识库流程包括输入 PDF/Markdown/TXT/图片、OCR 与文本抽取、Chunk 切分与向量化、Hybrid Search + RAG、引用来源与 RAGAS 评估 [source: 示例.png, page: 1, chunk_id: demo_0]。

【上下文】
{context}

【用户问题】
{question}

请给出答案："""


class RAGChain:
    def __init__(self, settings: Settings, retriever: HybridRetriever):
        self.settings = settings
        self.retriever = retriever
        self.rewriter = QueryRewriter(settings)

    def answer(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        rewritten_query = self.rewriter.rewrite(query)
        queries = [query]
        if rewritten_query and rewritten_query != query:
            queries.append(rewritten_query)
        contexts = self.retriever.search_many(queries, top_k=top_k)
        context_text = self._build_context(contexts)
        prompt = RAG_PROMPT.format(context=context_text or "无可用上下文。", question=query)
        answer = self._call_llm(prompt, contexts)
        return {
            "answer": answer,
            "rewritten_query": rewritten_query,
            "sources": self._format_sources(contexts),
            "contexts": contexts,
        }

    def _build_context(self, contexts: List[Dict[str, Any]], max_chars: int = 4500) -> str:
        parts = []
        used = 0
        for item in contexts:
            metadata = item.get("metadata", {})
            header = (
                f"[source: {metadata.get('source', '')}, page: {metadata.get('page', '')}, "
                f"chunk_id: {metadata.get('chunk_id', '')}]"
            )
            content = item.get("content", "").strip()
            block = f"{header}\n{content}"
            if used + len(block) > max_chars:
                remaining = max_chars - used
                if remaining > 120:
                    parts.append(block[:remaining].strip())
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)

    def _call_llm(self, prompt: str, contexts: List[Dict[str, Any]]) -> str:
        if self.settings.openai_api_key:
            try:
                from langchain_openai import ChatOpenAI  # type: ignore

                llm = ChatOpenAI(
                    model=self.settings.openai_model,
                    api_key=self.settings.openai_api_key,
                    base_url=self.settings.openai_base_url or None,
                    temperature=0,
                )
                response = llm.invoke(prompt)
                return str(getattr(response, "content", response)).strip()
            except Exception as exc:
                return self._mock_answer(contexts, warning=f"OpenAI 调用失败，已切换 Mock LLM：{exc}")
        return self._mock_answer(contexts)

    def _mock_answer(self, contexts: List[Dict[str, Any]], warning: str | None = None) -> str:
        if not contexts:
            prefix = warning + "\n" if warning else ""
            return prefix + "根据当前知识库，我无法确定。"

        lines = []
        if warning:
            lines.append(warning)
        else:
            lines.append("当前没有配置 OPENAI_API_KEY，因此系统使用 Mock LLM。")
        lines.append("以下是根据检索上下文生成的简化回答：")
        for index, item in enumerate(contexts[:3], start=1):
            metadata = item.get("metadata", {})
            snippet = " ".join(item.get("content", "").split())[:260]
            lines.append(
                f"{index}. {snippet} "
                f"[source: {metadata.get('source', '')}, page: {metadata.get('page', '')}, "
                f"chunk_id: {metadata.get('chunk_id', '')}]"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_sources(contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        sources = []
        seen = set()
        for item in contexts:
            metadata = item.get("metadata", {})
            chunk_id = str(metadata.get("chunk_id", ""))
            if not chunk_id or chunk_id in seen:
                continue
            seen.add(chunk_id)
            page = metadata.get("page")
            try:
                page = int(page) if page != "" else None
            except Exception:
                page = None
            sources.append(
                {
                    "source": str(metadata.get("source", "")),
                    "page": page,
                    "chunk_id": chunk_id,
                    "document_id": str(metadata.get("document_id", "")),
                    "score": float(item.get("score", 0.0)),
                }
            )
        return sources
