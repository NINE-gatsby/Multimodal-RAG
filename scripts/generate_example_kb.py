from __future__ import annotations

import argparse
import os
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


AS_OF = "2026-06-06"


PDF_DOCS = [
    (
        "ai_industry_brief_2026_multimodal_agents.pdf",
        "AI Industry Brief 2026: Multimodal Models and Agentic Workflows",
        [
            (
                "Executive summary",
                "Recent AI development is moving from chat-only assistants toward multimodal systems "
                "that combine text, image, audio, video, code, tool use, and retrieval. Enterprises "
                "increasingly evaluate agentic AI as workflow automation that can plan, call tools, "
                "inspect results, and escalate uncertain cases to humans.",
            ),
            (
                "Multimodal direction",
                "The practical value of multimodal AI is strongest when models can read charts, screenshots, "
                "documents, tables, and images in the same workflow. For a RAG system, this means the knowledge "
                "base should include PDF reports, Markdown notes, plain text logs, and OCR-friendly image evidence.",
            ),
            (
                "Agent adoption",
                "2025 industry surveys reported broad experimentation with generative AI and growing deployment "
                "of AI agents. The gap is no longer only model quality. Integration, governance, evaluation, "
                "observability, and data access are the bottlenecks for scaled adoption.",
            ),
            (
                "RAG implications",
                "A production RAG stack should track source files, chunk ids, retrieval scores, and evaluation data. "
                "Good evaluation questions should cover factual answers, stale facts, cross-document synthesis, and "
                "cases where the system must say it cannot determine the answer.",
            ),
        ],
    ),
    (
        "ai_infrastructure_inference_chips_2026.pdf",
        "AI Infrastructure 2026: Inference, GPUs, and Cost Pressure",
        [
            (
                "Executive summary",
                "AI infrastructure is shifting from training-only capacity planning to inference-first operations. "
                "Reasoning models, agentic workflows, and multimodal generation increase demand for low-latency "
                "serving, high memory bandwidth, and efficient batching.",
            ),
            (
                "Hardware trend",
                "Rack-scale GPU systems and competing accelerators emphasize inference throughput, lower precision, "
                "faster interconnects, and data-center scale deployment. The business objective is to reduce cost "
                "per useful answer, not simply to maximize benchmark tokens.",
            ),
            (
                "Operational trend",
                "Inference cost is affected by prompt length, retrieval context size, output length, model choice, "
                "cache hit rate, and tool-call loops. Teams often combine smaller models, RAG, routing, and "
                "specialized tools to control cost while preserving answer quality.",
            ),
            (
                "RAG implications",
                "Knowledge-base design directly affects inference spend. Clean chunks, compact citations, and good "
                "top-k settings reduce prompt bloat. Evaluation should measure both answer quality and context efficiency.",
            ),
        ],
    ),
    (
        "ai_governance_eu_ai_act_2025_2026.pdf",
        "AI Governance 2025-2026: EU AI Act and GPAI Obligations",
        [
            (
                "Executive summary",
                "AI governance has become an implementation topic. The EU AI Act introduced phased obligations for "
                "AI systems and general-purpose AI model providers. From August 2025, GPAI-related transparency, "
                "copyright, and safety obligations became a key compliance focus in Europe.",
            ),
            (
                "Compliance themes",
                "Organizations using or building AI systems should document model providers, data sources, intended "
                "use, human oversight, output monitoring, and risk controls. For high-impact deployments, auditability "
                "and incident response become part of the product design.",
            ),
            (
                "Enterprise trend",
                "Companies are building AI governance offices, model registries, approval workflows, and evaluation "
                "records. This mirrors security and privacy programs: policy alone is not enough; teams need repeatable "
                "evidence and operational controls.",
            ),
            (
                "RAG implications",
                "RAG systems help governance by preserving citations, separating private knowledge from model weights, "
                "and making retrieved evidence visible. However, they still need access control, logging, data retention "
                "rules, and evaluation datasets.",
            ),
        ],
    ),
]


MARKDOWN_DOCS = {
    "multimodal_ai_market_notes.md": """# 多模态 AI 市场观察（样例知识库）

更新时间：2026-06-06

## 核心判断

多模态 AI 正在从“能看图聊天”走向“跨文档、跨界面、跨工具执行任务”。企业场景里，模型需要同时理解 PDF 报告、截图、表格、客服记录、代码片段和图片 OCR 文本。

## 近期发展

- 多模态模型更强调长上下文、视觉推理、视频理解和工具调用。
- 企业更关注模型能否稳定连接内部系统，而不是单次问答表现。
- RAG 系统的文件类型覆盖能力变得更重要：PDF、Markdown、TXT、图片 OCR 都需要统一入库。

## 可问问题

- 多模态 AI 为什么适合企业知识库？
- 本项目需要支持哪些文件格式？
- 为什么图片 OCR 对多模态 RAG 很重要？
""",
    "agentic_ai_enterprise_playbook.md": """# 企业 Agentic AI 落地手册（样例）

更新时间：2026-06-06

## 背景

Agentic AI 指能够围绕目标进行规划、调用工具、观察结果并继续执行的 AI 系统。它不同于只生成文本的聊天机器人，更接近“带权限和约束的流程助手”。

## 典型流程

- 检索企业知识库，理解上下文。
- 调用工具，例如工单系统、CRM、数据查询接口。
- 根据结果继续追问或执行下一步。
- 在不确定或高风险场景中交给人工确认。

## 关键风险

- 工具调用权限过宽。
- 缺少审计日志。
- 错误结果被自动传播。
- 评估集没有覆盖真实业务边界。
""",
    "ai_regulation_and_governance_notes.md": """# AI 治理与合规笔记（样例）

更新时间：2026-06-06

## 监管趋势

AI 治理正在从原则讨论进入执行阶段。欧盟 AI Act 对通用 AI 模型、透明度、版权政策、安全评估和风险管理提出了分阶段要求。企业即使不是模型开发商，也需要关注供应商、数据来源、使用场景和输出审计。

## 企业需要准备的材料

- 模型与供应商清单。
- 知识库数据来源说明。
- 高风险用途识别。
- 人工复核流程。
- 评估报告与失败案例记录。

## 与 RAG 的关系

RAG 可以把回答和来源绑定起来，有助于解释性与审计。但 RAG 不能自动解决所有合规问题，仍然需要权限控制、日志、数据保留策略和错误响应机制。
""",
}


TEXT_DOCS = {
    "ai_rag_evaluation_questions.txt": """AI 行业 RAG 评估问题样例
更新时间：2026-06-06

1. 多模态 AI 为什么需要同时处理 PDF、Markdown、TXT 和图片？
标准答案：因为企业知识通常分布在报告、笔记、日志、截图和图片资料中，多模态 RAG 需要把这些证据统一检索。

2. Agentic AI 的主要风险是什么？
标准答案：工具权限、错误自动传播、缺少审计日志、缺少人工复核和评估覆盖不足。

3. 推理成本为什么影响 AI 产品设计？
标准答案：推理成本与上下文长度、模型选择、输出长度、工具调用次数和缓存命中率有关，直接影响产品毛利和可扩展性。

4. RAGAS 适合评估哪些方面？
标准答案：RAGAS 可用于评估回答忠实度、答案相关性、上下文精确率和上下文召回率，但评估集质量会明显影响分数。
""",
    "ai_inference_ops_checklist.txt": """AI 推理运维检查清单（样例）
更新时间：2026-06-06

- 记录每次回答使用的模型、top-k、prompt 长度和输出长度。
- 对长文档进行合理 chunk，避免把无关内容塞入上下文。
- 通过缓存、模型路由和短上下文策略控制推理成本。
- 对 Agent 工具调用设置权限边界和人工确认。
- 建立评估集，覆盖近期 AI 行业发展、多模态资料和合规问题。
- 对图片资料进行 OCR，并保留原图文件名用于引用。
""",
}


IMAGE_CARDS = [
    (
        "ai_multimodal_pipeline.png",
        "多模态 AI 知识库流程",
        ["PDF / Markdown / TXT / 图片", "OCR 与文本抽取", "Chunk 切分与向量化", "Hybrid Search + RAG", "引用来源 + RAGAS 评估"],
        (32, 93, 166),
    ),
    (
        "agentic_ai_workflow.png",
        "Agentic AI 企业工作流",
        ["目标理解", "任务规划", "检索知识库", "调用工具", "人工确认", "审计日志"],
        (25, 135, 84),
    ),
    (
        "ai_inference_cost_map.jpg",
        "AI 推理成本影响因素",
        ["模型大小", "上下文长度", "Top-K 设置", "输出长度", "工具调用次数", "缓存命中率"],
        (170, 91, 41),
    ),
    (
        "ai_governance_matrix.jpg",
        "AI 治理矩阵",
        ["透明度", "版权政策", "安全评估", "风险分级", "人工监督", "事件响应"],
        (126, 87, 194),
    ),
]


def pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    lines = [title, f"Knowledge-base sample document, as of {AS_OF}", ""]
    for heading, body in sections:
        lines.append(heading.upper())
        lines.extend(textwrap.wrap(body, width=92))
        lines.append("")

    pages = [lines[index : index + 48] for index in range(0, len(lines), 48)]
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = []
    for page_index, page_lines in enumerate(pages):
        page_obj = 3 + page_index * 2
        content_obj = page_obj + 1
        kids.append(f"{page_obj} 0 R")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> "
            f"/F2 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> >> >> "
            f"/Contents {content_obj} 0 R >>"
        )
        stream_parts = ["BT"]
        y = 744
        for line_index, line in enumerate(page_lines):
            is_heading = line and line.isupper() and len(line) < 70
            font = "F2" if line_index == 0 or is_heading else "F1"
            size = 16 if line_index == 0 and page_index == 0 else 10 if font == "F1" else 12
            stream_parts.append(f"/{font} {size} Tf 54 {y} Td ({pdf_escape(line)}) Tj")
            y -= 15
        stream_parts.append("ET")
        stream = "\n".join(stream_parts)
        objects.append(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream")

    objects.insert(1, f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>")
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_number, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode("latin-1"))
        pdf.extend(obj.encode("latin-1"))
        pdf.extend(b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1"))
    path.write_bytes(pdf)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]:
        if os.path.exists(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_card(path: Path, title: str, bullets: list[str], color: tuple[int, int, int]) -> None:
    image = Image.new("RGB", (1400, 900), (248, 250, 252))
    draw = ImageDraw.Draw(image)
    title_font = load_font(54)
    bullet_font = load_font(38)
    small_font = load_font(24)

    draw.rectangle([0, 0, 1400, 140], fill=color)
    draw.text((70, 38), title, fill="white", font=title_font)
    draw.text((70, 158), f"样例知识库图片 | OCR-friendly | as of {AS_OF}", fill=(75, 85, 99), font=small_font)
    for index, bullet in enumerate(bullets, start=1):
        y = 240 + (index - 1) * 105
        draw.rounded_rectangle([80, y, 1320, y + 82], radius=18, fill="white", outline=(203, 213, 225), width=2)
        draw.ellipse([104, y + 22, 138, y + 56], fill=color)
        draw.text((121, y + 39), str(index), fill="white", font=small_font, anchor="mm")
        draw.text((168, y + 22), bullet, fill=(15, 23, 42), font=bullet_font)
    draw.text((80, 828), "可问：这张图总结了哪些 AI 行业趋势？这些趋势如何影响多模态 RAG？", fill=(51, 65, 85), font=small_font)

    if path.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(path, quality=94)
    else:
        image.save(path)


def write_index(output_dir: Path) -> None:
    index = f"""# AI 行业近期发展样例知识库

生成日期：{AS_OF}
目标路径：{output_dir}

## 文件清单

### PDF
- ai_industry_brief_2026_multimodal_agents.pdf
- ai_infrastructure_inference_chips_2026.pdf
- ai_governance_eu_ai_act_2025_2026.pdf

### Markdown
- multimodal_ai_market_notes.md
- agentic_ai_enterprise_playbook.md
- ai_regulation_and_governance_notes.md

### TXT
- ai_rag_evaluation_questions.txt
- ai_inference_ops_checklist.txt

### 图片
- ai_multimodal_pipeline.png
- agentic_ai_workflow.png
- ai_inference_cost_map.jpg
- ai_governance_matrix.jpg

## 建议测试问题

1. 多模态 AI 为什么需要 OCR？
2. Agentic AI 和普通聊天机器人有什么区别？
3. 推理成本受哪些因素影响？
4. EU AI Act 对通用 AI 模型有什么治理启示？
5. RAGAS 可以评估 RAG 系统的哪些指标？
"""
    (output_dir / "README_知识库样例说明.md").write_text(index, encoding="utf-8")


def generate(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, title, sections in PDF_DOCS:
        make_pdf(output_dir / filename, title, sections)
    for filename, content in MARKDOWN_DOCS.items():
        (output_dir / filename).write_text(content, encoding="utf-8")
    for filename, content in TEXT_DOCS.items():
        (output_dir / filename).write_text(content, encoding="utf-8")
    for filename, title, bullets, color in IMAGE_CARDS:
        make_card(output_dir / filename, title, bullets, color)
    write_index(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=r"C:\Users\HP\Desktop\example")
    args = parser.parse_args()
    output_dir = Path(args.out)
    generate(output_dir)
    files = sorted(path for path in output_dir.iterdir() if path.is_file())
    print(f"Generated {len(files)} files in {output_dir}")
    for path in files:
        print(f"{path.name}\t{path.stat().st_size}")


if __name__ == "__main__":
    main()
