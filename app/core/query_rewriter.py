from __future__ import annotations

import re

from app.config import Settings


QUERY_REWRITE_PROMPT = """请将下面的用户问题改写成更适合知识库检索的查询语句。
要求：
1. 保留原始语义。
2. 补全可能缺失的关键词。
3. 不要引入与问题无关的新信息。
4. 输出一条简洁的检索查询。

用户问题：
{query}

改写后的查询："""


class QueryRewriter:
    def __init__(self, settings: Settings):
        self.settings = settings

    def rewrite(self, query: str) -> str:
        query = query.strip()
        if not query:
            return query
        if self.settings.openai_api_key:
            rewritten = self._rewrite_with_openai(query)
            if rewritten:
                return rewritten
        return self._heuristic_rewrite(query)

    def _rewrite_with_openai(self, query: str) -> str:
        try:
            from langchain_openai import ChatOpenAI  # type: ignore

            llm = ChatOpenAI(
                model=self.settings.openai_model,
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url or None,
                temperature=0,
            )
            response = llm.invoke(QUERY_REWRITE_PROMPT.format(query=query))
            return str(getattr(response, "content", response)).strip()
        except Exception:
            return ""

    @staticmethod
    def _heuristic_rewrite(query: str) -> str:
        query = re.sub(r"\s+", " ", query).strip()
        query = query.strip("？?。.!！")
        return query
