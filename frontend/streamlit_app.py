from __future__ import annotations

import os
import threading
import time
import traceback
from typing import Any, Dict, List

import httpx
import streamlit as st


API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


EVAL_METRICS = [
    ("faithfulness", "Faithfulness"),
    ("answer_relevancy", "Answer Relevancy"),
    ("context_precision", "Context Precision"),
    ("context_recall", "Context Recall"),
]


def normalize_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = 0.0
    return max(0.0, min(1.0, score))


def score_level(score: float) -> str:
    if score >= 0.8:
        return "优秀"
    if score >= 0.6:
        return "良好"
    if score >= 0.4:
        return "一般"
    return "较差"


def evaluation_summary(score: float) -> str:
    if score >= 0.8:
        return "RAG 效果优秀，检索与回答质量较高"
    if score >= 0.6:
        return "RAG 效果良好，但仍有优化空间"
    if score >= 0.4:
        return "RAG 效果一般，建议优化知识库和检索策略"
    return "RAG 效果较差，建议检查评测集、知识库内容、Embedding 模型和 Top-K 参数"


def context_to_text(context: Any) -> str:
    if isinstance(context, dict):
        for key in ("content", "page_content", "text"):
            value = context.get(key)
            if value:
                return str(value)
        return "\n".join(f"{key}: {value}" for key, value in context.items() if value is not None)
    return str(context)


def render_sources(sources: List[Dict[str, Any]]) -> None:
    if not sources:
        st.caption("暂无来源。")
        return

    rows = []
    for source in sources:
        score = source.get("score", "")
        try:
            score = f"{float(score):.4f}"
        except (TypeError, ValueError):
            score = ""
        rows.append(
            {
                "source": source.get("source", ""),
                "page": source.get("page", ""),
                "score": score,
                "chunk_id": source.get("chunk_id", ""),
            }
        )
    st.table(rows)


def render_sample_metrics(item: Dict[str, Any]) -> None:
    columns = st.columns(4)
    for column, (key, label) in zip(columns, EVAL_METRICS):
        score = normalize_score(item.get(key, 0.0))
        with column:
            st.metric(label, f"{score:.2f}")
            st.caption(score_level(score))


def render_evaluation_details(details: List[Dict[str, Any]]) -> None:
    if not details:
        st.info("暂无详细评估样本。")
        return

    for index, item in enumerate(details, start=1):
        st.markdown(f"#### 样本 {index}")
        st.markdown("**Question**")
        st.write(item.get("question") or "无")
        st.markdown("**Ground Truth**")
        st.write(item.get("ground_truth") or "无")
        st.markdown("**Answer**")
        st.write(item.get("answer") or "无")

        st.markdown("**该样本指标**")
        render_sample_metrics(item)

        contexts = item.get("contexts") or []
        with st.expander(f"Retrieved Contexts ({len(contexts)})", expanded=False):
            if not contexts:
                st.caption("暂无检索上下文。")
            for context_index, context in enumerate(contexts, start=1):
                st.markdown(f"**Context {context_index}**")
                st.text(context_to_text(context))

        st.markdown("**Sources**")
        render_sources(item.get("sources") or [])
        if index != len(details):
            st.divider()


def render_evaluation_result(result: Dict[str, Any]) -> None:
    st.subheader("评估结果概览")

    if result.get("engine") == "heuristic":
        st.warning("当前使用启发式评估，RAGAS 未成功运行，结果仅供参考。")
        debug_error = result.get("debug_error")
        if debug_error:
            debug_stage = result.get("debug_stage") or "unknown"
            with st.expander(f"RAGAS 调试信息：{debug_stage}", expanded=False):
                st.code(str(debug_error), language="text")

    message = result.get("message")
    if message:
        st.caption(str(message))

    metrics = result.get("metrics") or {}
    scores = [normalize_score(metrics.get(key, 0.0)) for key, _ in EVAL_METRICS]
    columns = st.columns(4)
    for column, score, (_, label) in zip(columns, scores, EVAL_METRICS):
        with column:
            st.metric(label, f"{score:.2f}")
            st.progress(score)
            st.caption(score_level(score))

    average_score = sum(scores) / len(scores) if scores else 0.0
    st.info(f"总评结论：{evaluation_summary(average_score)}（平均分 {average_score:.2f}）")

    details = result.get("details") or []
    if st.toggle("查看详细评估报告", value=False):
        render_evaluation_details(details)


def render_evaluation_error(exc: Exception) -> None:
    trace = traceback.format_exc()
    print(f"评估失败: {exc}\n{trace}", flush=True)
    st.error(f"评估失败：{type(exc).__name__}: {exc}")
    with st.expander("评估异常详情", expanded=False):
        st.code(trace, language="text")


st.set_page_config(page_title="多模态 RAG 文档问答", layout="wide")
st.title("基于多模态RAG的多源异构文档智能问答系统")


def api_get(path: str) -> Dict[str, Any] | List[Dict[str, Any]]:
    with httpx.Client(timeout=20, trust_env=False) as client:
        response = client.get(f"{API_BASE}{path}")
        response.raise_for_status()
        return response.json()


def api_post(path: str, timeout: float = 120, **kwargs: Any) -> Dict[str, Any]:
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        response = client.post(f"{API_BASE}{path}", **kwargs)
        response.raise_for_status()
        return response.json()


def api_delete(path: str) -> Dict[str, Any]:
    with httpx.Client(timeout=20, trust_env=False) as client:
        response = client.delete(f"{API_BASE}{path}")
        response.raise_for_status()
        return response.json()


def stop_streamlit_process(delay: float = 0.5) -> None:
    def stop() -> None:
        time.sleep(delay)
        os._exit(0)

    threading.Thread(target=stop, daemon=True).start()


def request_service_shutdown() -> None:
    try:
        api_post("/shutdown")
    except Exception as exc:
        st.warning(f"FastAPI 停止请求失败：{type(exc).__name__}: {exc}")
    st.info("正在停止服务...")
    stop_streamlit_process()


with st.sidebar:
    st.header("知识库")
    health_placeholder = st.empty()
    try:
        health = api_get("/health")
        health_placeholder.success(f"API 已连接 · {health['status']} · {health['vector_backend']}")
    except Exception as exc:
        health_placeholder.error(f"API 未连接: {type(exc).__name__}: {exc}")
        st.exception(exc)
        print("Health check failed:", repr(exc), flush=True)

    uploaded = st.file_uploader(
        "上传文档",
        type=["pdf", "md", "markdown", "txt", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
    )
    if uploaded and st.button("入库", type="primary", use_container_width=True):
        try:
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
            result = api_post("/upload", files=files)
            st.success(f"{result['filename']} · {result['chunks']} chunks")
        except httpx.HTTPStatusError as exc:
            st.error(exc.response.text)
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("已入库文档")
    try:
        docs = api_get("/documents")
        if docs:
            for doc in docs:
                with st.container(border=True):
                    st.caption(doc["document_id"])
                    st.write(doc["filename"])
                    st.caption(f"{doc['file_type']} · {doc['chunks']} chunks")
                    if st.button("删除", key=f"delete_{doc['document_id']}", use_container_width=True):
                        api_delete(f"/documents/{doc['document_id']}")
                        st.rerun()
        else:
            st.info("暂无文档")
    except Exception as exc:
        st.warning(f"无法读取文档列表：{exc}")

    st.divider()
    top_k = st.slider("Top-K", min_value=1, max_value=20, value=5, step=1)
    if st.button("运行评估", use_container_width=True):
        try:
            result = api_post("/evaluate", timeout=300)
            st.session_state.eval_result = result
            st.session_state.eval_error = None
        except Exception as exc:
            st.session_state.eval_result = None
            st.session_state.eval_error = exc

    st.divider()
    if st.button("停止服务", use_container_width=True):
        request_service_shutdown()
        st.stop()


if st.session_state.get("eval_error") is not None:
    render_evaluation_error(st.session_state.eval_error)

if st.session_state.get("eval_result") is not None:
    render_evaluation_result(st.session_state.eval_result)
    st.divider()


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("引用来源"):
                for source in message["sources"]:
                    st.code(
                        f"source={source.get('source')} page={source.get('page')} "
                        f"chunk_id={source.get('chunk_id')} score={source.get('score')}",
                        language="text",
                    )

query = st.chat_input("输入你的问题")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("检索并生成回答..."):
            try:
                result = api_post("/chat", json={"query": query, "top_k": top_k})
                answer = result["answer"]
                st.markdown(answer)
                st.caption(f"rewritten_query: {result.get('rewritten_query', '')}")
                if result.get("sources"):
                    with st.expander("引用来源", expanded=True):
                        for source in result["sources"]:
                            st.code(
                                f"source={source.get('source')} page={source.get('page')} "
                                f"chunk_id={source.get('chunk_id')} score={source.get('score')}",
                                language="text",
                            )
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": result.get("sources", [])}
                )
            except Exception as exc:
                st.error(str(exc))
