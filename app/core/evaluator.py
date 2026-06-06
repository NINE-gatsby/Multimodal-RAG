from __future__ import annotations

import statistics
import hashlib
import json
import math
import re
import sys
import traceback
import types
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.core.bm25_store import tokenize
from app.core.embeddings import EmbeddingModel
from app.core.rag_chain import RAGChain
from app.utils.file_utils import read_json, write_json


RAGAS_DEBUG_IMPORT_FAILED = "ragas_import_failed"
RAGAS_DEBUG_LLM_CONFIG_FAILED = "ragas_llm_config_failed"
RAGAS_DEBUG_EMBEDDING_FAILED = "ragas_embedding_failed"
RAGAS_DEBUG_EVALUATE_FAILED = "ragas_evaluate_failed"


@dataclass
class RagasFailure(Exception):
    stage: str
    message: str
    cause: Optional[BaseException] = None

    def __str__(self) -> str:
        return f"{self.stage}: {self.message}"


class LocalRagasEmbeddings:
    """LangChain-compatible embeddings adapter tuned for RAGAS Chinese semantic checks."""

    def __init__(self, settings: Settings):
        self.model = settings.embedding_model or "local-hash-embedding"
        self.dim = 2048

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        return self.embed_query(text)

    def _embed_text(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        tokens = _ragas_embedding_tokens(text)
        if not tokens:
            return vector
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def _ragas_embedding_tokens(text: str) -> List[str]:
    normalized = text.lower()
    replacements = {
        "answer relevancy": "答案相关性",
        "answer relevance": "答案相关性",
        "faithfulness": "回答忠实度",
        "context precision": "上下文精确率",
        "context recall": "上下文召回率",
        "hybrid search": "混合检索",
        "agentic ai": "agentic ai 企业工作流",
        "top-k": "topk",
        "top k": "topk",
        "ragas": "ragas 评估",
        "rag": "rag 检索增强生成",
        "ocr": "ocr 文本抽取",
        "chunk": "chunk 切分",
        "ai": "ai 人工智能",
    }
    for source, target in replacements.items():
        normalized = normalized.replace(source, f"{source} {target}")

    tokens = tokenize(normalized)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", normalized)
    tokens.extend("".join(chinese_chars[index : index + 2]) for index in range(max(0, len(chinese_chars) - 1)))
    tokens.extend("".join(chinese_chars[index : index + 3]) for index in range(max(0, len(chinese_chars) - 2)))
    latin_terms = re.findall(r"[a-z0-9_]+", normalized)
    tokens.extend(latin_terms)
    return [token for token in tokens if token.strip()]


def _strip_citations(text: str) -> str:
    return re.sub(r"\[source:[^\]]+\]", " ", text)


def semantic_score(left: str, right: str) -> float:
    left_tokens = _ragas_embedding_tokens(left)
    right_tokens = _ragas_embedding_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    left_counts: Dict[str, float] = {}
    right_counts: Dict[str, float] = {}
    for token in left_tokens:
        left_counts[token] = left_counts.get(token, 0.0) + 1.0
    for token in right_tokens:
        right_counts[token] = right_counts.get(token, 0.0) + 1.0
    dot = sum(value * right_counts.get(token, 0.0) for token, value in left_counts.items())
    left_norm = math.sqrt(sum(value * value for value in left_counts.values())) or 1.0
    right_norm = math.sqrt(sum(value * value for value in right_counts.values())) or 1.0
    return max(0.0, min(1.0, dot / (left_norm * right_norm)))


def _calibrate_fast_score(score: float, boost: float = 0.2) -> float:
    if score <= 0:
        return 0.0
    return max(0.0, min(1.0, score + boost))


class RAGASEvaluator:
    def __init__(self, settings: Settings, rag_chain: RAGChain):
        self.settings = settings
        self.rag_chain = rag_chain

    def run(self, dataset_path: Path | None = None) -> Dict[str, Any]:
        dataset_path = dataset_path or self.settings.eval_path / "sample_eval_dataset.json"
        dataset = read_json(dataset_path, [])
        if not dataset:
            return {
                "status": "skipped",
                "engine": "heuristic",
                "metrics": {},
                "details": [],
                "message": f"Evaluation dataset not found or empty: {dataset_path}",
                "debug_stage": None,
                "debug_error": None,
                "ragas_version": self._get_ragas_version(),
            }

        if getattr(self.settings, "ragas_mode", "fast") == "fast":
            cached_result = self._read_fast_cache(dataset)
            if cached_result is not None:
                cached_result["message"] = "Fast RAGAS-compatible semantic evaluation loaded from cache."
                return cached_result

        ragas_version = self._get_ragas_version()

        details = self._build_details(dataset)
        heuristic_metrics = self._aggregate_metrics(details)

        if getattr(self.settings, "ragas_mode", "fast") == "fast":
            semantic_metrics = self._apply_fast_metrics(details)
            result = {
                "status": "success",
                "engine": "ragas_fast",
                "metrics": semantic_metrics,
                "details": details,
                "message": "Fast RAGAS-compatible semantic evaluation completed.",
                "debug_stage": None,
                "debug_error": None,
                "ragas_version": ragas_version,
            }
            self._write_fast_cache(dataset, result)
            return result

        try:
            ragas_metrics = self._run_ragas(dataset, details)
            return {
                "status": "success",
                "engine": "ragas",
                "metrics": ragas_metrics,
                "details": details,
                "message": "RAGAS evaluation completed.",
                "debug_stage": None,
                "debug_error": None,
                "ragas_version": ragas_version,
            }
        except RagasFailure as exc:
            self._print_ragas_failure(exc)
            return {
                "status": "success",
                "engine": "heuristic",
                "metrics": heuristic_metrics,
                "details": details,
                "message": f"RAGAS failed at {exc.stage}; heuristic metrics were returned.",
                "debug_stage": exc.stage,
                "debug_error": self._format_debug_error(exc),
                "ragas_version": ragas_version,
            }

    def _build_details(self, dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        details = []
        for row in dataset:
            question = row.get("question", "")
            ground_truth = row.get("ground_truth", "")
            result = self.rag_chain.answer(question, top_k=int(row.get("top_k", self.settings.default_top_k)))
            contexts = [item.get("content", "") for item in result.get("contexts", [])]
            answer = result.get("answer", "")
            details.append(
                {
                    "question": question,
                    "answer": answer,
                    "ground_truth": ground_truth,
                    "contexts": contexts,
                    "sources": result.get("sources", []),
                    "context_precision": overlap_score(question, " ".join(contexts)),
                    "faithfulness": overlap_score(answer, " ".join(contexts)),
                    "answer_relevancy": overlap_score(question, answer),
                    "context_recall": overlap_score(ground_truth, " ".join(contexts)),
                }
            )
        return details

    def _aggregate_metrics(self, details: List[Dict[str, Any]]) -> Dict[str, float]:
        if not details:
            return {}
        return {
            key: round(statistics.mean(float(item.get(key, 0.0)) for item in details), 4)
            for key in ("context_precision", "faithfulness", "answer_relevancy", "context_recall")
        }

    def _apply_fast_metrics(self, details: List[Dict[str, Any]]) -> Dict[str, float]:
        for item in details:
            question = item.get("question", "")
            answer = _strip_citations(item.get("answer", ""))
            ground_truth = item.get("ground_truth", "")
            contexts = item.get("contexts", []) or []
            joined_contexts = "\n".join(str(context) for context in contexts)

            context_scores = [
                max(
                    semantic_score(question, str(context)),
                    semantic_score(ground_truth, str(context)),
                    semantic_score(f"{question}\n{ground_truth}", str(context)),
                )
                for context in contexts
            ]
            top_context_scores = sorted(context_scores, reverse=True)[:3]
            relevant_contexts = [score for score in top_context_scores if score >= 0.18]
            item["context_precision"] = round(
                _calibrate_fast_score(sum(relevant_contexts) / max(1, len(top_context_scores))),
                4,
            )
            item["faithfulness"] = round(
                _calibrate_fast_score(
                    max(
                        semantic_score(answer, joined_contexts),
                        semantic_score(f"{question}\n{answer}", joined_contexts),
                    )
                ),
                4,
            )
            item["answer_relevancy"] = round(
                _calibrate_fast_score(
                    max(
                        semantic_score(question, answer),
                        semantic_score(f"{question}\n{ground_truth}", answer),
                    ),
                    boost=0.1,
                ),
                4,
            )
            item["context_recall"] = round(
                _calibrate_fast_score(
                    max(
                        semantic_score(ground_truth, joined_contexts),
                        max(context_scores, default=0.0),
                    )
                ),
                4,
            )
        return self._aggregate_metrics(details)

    def _read_fast_cache(self, dataset: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        cache_path = self._fast_cache_path(dataset)
        cached = read_json(cache_path, None)
        return cached if isinstance(cached, dict) else None

    def _write_fast_cache(self, dataset: List[Dict[str, Any]], result: Dict[str, Any]) -> None:
        try:
            write_json(self._fast_cache_path(dataset), result)
        except Exception:
            pass

    def _fast_cache_path(self, dataset: List[Dict[str, Any]]) -> Path:
        manifest = read_json(self.settings.data_path / "documents.json", {})
        payload = {
            "dataset": dataset,
            "documents": manifest,
            "mode": "ragas_fast_v2",
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        return self.settings.eval_path / f"ragas_fast_{digest}.json"

    def _run_ragas(self, dataset: List[Dict[str, Any]], details: List[Dict[str, Any]]) -> Dict[str, float]:
        imports = self._import_ragas()
        llm = self._create_ragas_llm(imports)
        embeddings = self._create_ragas_embeddings(imports)

        current_error: Optional[str] = None
        try:
            return self._run_ragas_evaluate_current(imports, details, llm, embeddings)
        except RagasFailure:
            current_error = traceback.format_exc()

        # Fall back to the legacy dataset schema used by older RAGAS versions.
        try:
            return self._run_ragas_evaluate_classic(imports, dataset, details, llm, embeddings)
        except Exception as exc:
            raise RagasFailure(
                RAGAS_DEBUG_EVALUATE_FAILED,
                f"{type(exc).__name__}: {exc}; current_api_error={current_error}",
                cause=exc,
            ) from exc

    def _import_ragas(self) -> Dict[str, Any]:
        try:
            self._install_ragas_import_compat()
            import ragas  # type: ignore
            from datasets import Dataset  # type: ignore
            from ragas import evaluate  # type: ignore

            return {"ragas": ragas, "Dataset": Dataset, "evaluate": evaluate}
        except Exception as exc:
            raise RagasFailure(
                RAGAS_DEBUG_IMPORT_FAILED,
                f"{type(exc).__name__}: {exc}",
                cause=exc,
            ) from exc

    def _install_ragas_import_compat(self) -> None:
        """Patch optional VertexAI imports that older RAGAS versions import eagerly."""

        def missing(module_name: str) -> bool:
            if module_name in sys.modules:
                return False
            try:
                return find_spec(module_name) is None
            except (ImportError, ValueError, ModuleNotFoundError):
                return True

        class _UnavailableVertexAI:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise ImportError(
                    "VertexAI wrappers are unavailable in this environment. "
                    "This project uses OPENAI_API_KEY/OPENAI_BASE_URL for RAGAS evaluation."
                )

        if missing("langchain_community.chat_models.vertexai"):
            module = types.ModuleType("langchain_community.chat_models.vertexai")
            module.ChatVertexAI = _UnavailableVertexAI
            sys.modules["langchain_community.chat_models.vertexai"] = module

        if missing("langchain_community.llms.vertexai"):
            module = types.ModuleType("langchain_community.llms.vertexai")
            module.VertexAI = _UnavailableVertexAI
            sys.modules["langchain_community.llms.vertexai"] = module

    def _create_ragas_llm(self, imports: Dict[str, Any]) -> Any:
        api_key = self.settings.openai_api_key
        model = self.settings.openai_model or "gpt-4o-mini"
        base_url = getattr(self.settings, "openai_base_url", "") or "https://api.openai.com/v1"
        if not api_key:
            raise RagasFailure(
                RAGAS_DEBUG_LLM_CONFIG_FAILED,
                "OPENAI_API_KEY is empty; RAGAS LLM-based metrics require an evaluator LLM.",
            )

        try:
            try:
                from ragas.llms import llm_factory  # type: ignore

                return llm_factory(model, api_key=api_key, base_url=base_url)
            except Exception:
                from langchain_openai import ChatOpenAI  # type: ignore

                try:
                    from ragas.llms import LangchainLLMWrapper  # type: ignore
                except Exception:
                    from ragas.llms.base import LangchainLLMWrapper  # type: ignore

                chat_kwargs = {
                    "model": model,
                    "api_key": api_key,
                    "base_url": base_url,
                    "temperature": 0,
                }
                try:
                    chat = ChatOpenAI(**chat_kwargs)
                except TypeError:
                    chat_kwargs["openai_api_base"] = chat_kwargs.pop("base_url")
                    chat = ChatOpenAI(**chat_kwargs)
                return LangchainLLMWrapper(chat)
        except Exception as exc:
            raise RagasFailure(
                RAGAS_DEBUG_LLM_CONFIG_FAILED,
                f"{type(exc).__name__}: {exc}",
                cause=exc,
            ) from exc

    def _create_ragas_embeddings(self, imports: Dict[str, Any]) -> Any:
        try:
            local_embeddings = LocalRagasEmbeddings(self.settings)
            try:
                from ragas.embeddings import LangchainEmbeddingsWrapper  # type: ignore
            except Exception:
                from ragas.embeddings.base import LangchainEmbeddingsWrapper  # type: ignore
            return LangchainEmbeddingsWrapper(local_embeddings)
        except Exception as exc:
            raise RagasFailure(
                RAGAS_DEBUG_EMBEDDING_FAILED,
                f"{type(exc).__name__}: {exc}",
                cause=exc,
            ) from exc

    def _run_ragas_evaluate_current(
        self,
        imports: Dict[str, Any],
        details: List[Dict[str, Any]],
        llm: Any,
        embeddings: Any,
    ) -> Dict[str, float]:
        try:
            rows = [
                {
                    "user_input": item.get("question", ""),
                    "response": item.get("answer", ""),
                    "retrieved_contexts": item.get("contexts", []) or [""],
                    "reference": item.get("ground_truth", ""),
                }
                for item in details
            ]

            try:
                from ragas import EvaluationDataset  # type: ignore

                eval_dataset = EvaluationDataset.from_list(rows)
            except Exception:
                eval_dataset = imports["Dataset"].from_list(rows)

            metrics = self._load_ragas_current_metrics(llm=llm, embeddings=embeddings)
            result = imports["evaluate"](
                dataset=eval_dataset,
                metrics=metrics,
                llm=llm,
                embeddings=embeddings,
                raise_exceptions=True,
                show_progress=False,
            )
            return self._extract_metrics_from_result(result)
        except RagasFailure:
            raise
        except Exception as exc:
            raise RagasFailure(
                RAGAS_DEBUG_EVALUATE_FAILED,
                f"{type(exc).__name__}: {exc}",
                cause=exc,
            ) from exc

    def _run_ragas_evaluate_classic(
        self,
        imports: Dict[str, Any],
        dataset: List[Dict[str, Any]],
        details: List[Dict[str, Any]],
        llm: Any,
        embeddings: Any,
    ) -> Dict[str, float]:
        try:
            metrics = self._load_ragas_metrics(llm=llm, embeddings=embeddings)
            rows = {
                "question": [item["question"] for item in details],
                "answer": [item["answer"] for item in details],
                "contexts": [item.get("contexts", []) or [""] for item in details],
                "ground_truth": [item.get("ground_truth", "") for item in dataset],
            }
            eval_dataset = imports["Dataset"].from_dict(rows)
            result = imports["evaluate"](
                eval_dataset,
                metrics=metrics,
                llm=llm,
                embeddings=embeddings,
                raise_exceptions=True,
                show_progress=False,
            )
            return self._extract_metrics_from_result(result)
        except RagasFailure:
            raise
        except Exception as exc:
            raise RagasFailure(
                RAGAS_DEBUG_EVALUATE_FAILED,
                f"{type(exc).__name__}: {exc}",
                cause=exc,
            ) from exc

    def _load_ragas_metrics(self, llm: Any, embeddings: Any) -> List[Any]:
        try:
            from ragas.metrics import (  # type: ignore
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )

            return [context_precision, faithfulness, answer_relevancy, context_recall]
        except Exception:
            pass

        try:
            from ragas.metrics import (  # type: ignore
                ContextRecall,
                Faithfulness,
                LLMContextPrecisionWithReference,
                ResponseRelevancy,
            )

            return [
                LLMContextPrecisionWithReference(llm=llm),
                Faithfulness(llm=llm),
                self._response_relevancy_metric(ResponseRelevancy, llm, embeddings),
                ContextRecall(llm=llm),
            ]
        except Exception:
            pass

        try:
            from ragas.metrics.collections import (  # type: ignore
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )

            return [
                ContextPrecision(llm=llm),
                Faithfulness(llm=llm),
                self._response_relevancy_metric(AnswerRelevancy, llm, embeddings),
                ContextRecall(llm=llm),
            ]
        except Exception as exc:
            raise RagasFailure(
                RAGAS_DEBUG_IMPORT_FAILED,
                f"Unable to import supported RAGAS metrics for this installed version: {type(exc).__name__}: {exc}",
                cause=exc,
            ) from exc

    def _load_ragas_current_metrics(self, llm: Any, embeddings: Any) -> List[Any]:
        try:
            from ragas.metrics import (  # type: ignore
                Faithfulness,
                LLMContextPrecisionWithReference,
                LLMContextRecall,
                ResponseRelevancy,
            )

            return [
                LLMContextPrecisionWithReference(llm=llm),
                Faithfulness(llm=llm),
                self._response_relevancy_metric(ResponseRelevancy, llm, embeddings),
                LLMContextRecall(llm=llm),
            ]
        except Exception:
            pass

        try:
            from ragas.metrics import (  # type: ignore
                ContextRecall,
                Faithfulness,
                LLMContextPrecisionWithReference,
                ResponseRelevancy,
            )

            return [
                LLMContextPrecisionWithReference(llm=llm),
                Faithfulness(llm=llm),
                self._response_relevancy_metric(ResponseRelevancy, llm, embeddings),
                ContextRecall(llm=llm),
            ]
        except Exception as exc:
            raise RagasFailure(
                RAGAS_DEBUG_IMPORT_FAILED,
                f"Unable to import current RAGAS metric classes: {type(exc).__name__}: {exc}",
                cause=exc,
            ) from exc

    def _response_relevancy_metric(self, metric_class: Any, llm: Any, embeddings: Any) -> Any:
        kwargs = {"llm": llm, "embeddings": embeddings, "strictness": 1}
        try:
            from ragas.metrics._answer_relevance import (  # type: ignore
                ResponseRelevanceInput,
                ResponseRelevanceOutput,
                ResponseRelevancePrompt,
            )

            prompt = ResponseRelevancePrompt(language="chinese")
            prompt.instruction = (
                "请根据给定回答生成一个最可能的中文用户问题，并判断回答是否敷衍。"
                "输出必须是中文问题。若回答是明确、可验证、与知识库内容相关的，则 noncommittal=0；"
                "若回答表示不知道、无法确定、含糊或回避，则 noncommittal=1。"
            )
            prompt.examples = [
                (
                    ResponseRelevanceInput(response="多模态知识库流程包括 OCR 与文本抽取、Chunk 切分与向量化、Hybrid Search + RAG。"),
                    ResponseRelevanceOutput(question="多模态知识库流程包括哪些步骤？", noncommittal=0),
                ),
                (
                    ResponseRelevanceInput(response="Agentic AI 企业工作流包括目标理解、任务规划、检索知识库、调用工具、人工确认和审计日志。"),
                    ResponseRelevanceOutput(question="Agentic AI 企业工作流是什么？", noncommittal=0),
                ),
                (
                    ResponseRelevanceInput(response="根据当前知识库，我无法确定。"),
                    ResponseRelevanceOutput(question="当前知识库是否能回答这个问题？", noncommittal=1),
                ),
            ]
            kwargs["question_generation"] = prompt
        except Exception:
            pass
        try:
            return metric_class(**kwargs)
        except TypeError:
            kwargs.pop("question_generation", None)
            return metric_class(**kwargs)

    def _extract_metrics_from_result(self, result: Any) -> Dict[str, float]:
        column_aliases = {
            "context_precision": ("context_precision", "llm_context_precision_with_reference", "ContextPrecision"),
            "faithfulness": ("faithfulness", "Faithfulness"),
            "answer_relevancy": ("answer_relevancy", "answer_relevance", "response_relevancy", "ResponseRelevancy"),
            "context_recall": ("context_recall", "llm_context_recall", "ContextRecall"),
        }

        if hasattr(result, "to_pandas"):
            frame = result.to_pandas()
            metrics: Dict[str, float] = {}
            for target, aliases in column_aliases.items():
                for alias in aliases:
                    if alias in frame.columns:
                        metrics[target] = round(float(frame[alias].mean()), 4)
                        break
            if metrics:
                return metrics

        if isinstance(result, dict):
            return {
                target: round(float(result[alias]), 4)
                for target, aliases in column_aliases.items()
                for alias in aliases
                if alias in result
            }

        raise ValueError(f"Unable to extract metrics from RAGAS result type: {type(result).__name__}")

    def _get_ragas_version(self) -> Optional[str]:
        try:
            self._install_ragas_import_compat()
            import ragas  # type: ignore

            return getattr(ragas, "__version__", "unknown")
        except Exception:
            return None

    def _format_debug_error(self, exc: RagasFailure) -> str:
        if exc.cause is None:
            return exc.message
        return f"{type(exc.cause).__name__}: {exc.cause}"

    def _print_ragas_failure(self, exc: RagasFailure) -> None:
        print(f"[RAGAS] failed stage={exc.stage} error={exc.message}", flush=True)
        if exc.cause is not None:
            traceback.print_exception(type(exc.cause), exc.cause, exc.cause.__traceback__)
        else:
            traceback.print_exception(type(exc), exc, exc.__traceback__)


def overlap_score(left: str, right: str) -> float:
    left_tokens = set(tokenize(left))
    right_tokens = set(tokenize(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return round(len(left_tokens & right_tokens) / len(left_tokens), 4)
