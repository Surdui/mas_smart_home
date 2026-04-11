"""
MiniRAG 知识中枢 (knowledge_base.py)
=====================================
极简本地 RAG 实现：从 knowledge/ 目录下的 Markdown 文件中，
通过关键词权重匹配检索与当前意图最相关的用户习惯段落，
为 Decision Planner 提供"背景事实"注入。

设计取舍（MVP 阶段）：
  - 不引入向量数据库，纯内存 + 关键词匹配。
  - 每个 Markdown 按「## 标题」拆分为独立段落（chunk）。
  - 检索时对每个 chunk 计算关键词命中得分，返回 Top-K。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ────────────────────── 语义目标 → 检索关键词映射 ──────────────────────
# 将 Planner 侧的英文 semantic_goal 映射为中文关键词集合，
# 用于在中文知识文档中做命中匹配。

GOAL_KEYWORD_MAP: dict[str, list[str]] = {
    "bedroom_cooling": ["空调", "温度", "冷气", "制冷", "降温", "25度", "28度"],
    "bedroom_heating": ["空调", "温度", "制热", "升温", "暖气"],
    "lighting_night":  ["灯光", "氛围灯", "主灯", "亮度", "色温", "晚上"],
    "lighting_morning": ["灯光", "主灯", "早晨", "亮度"],
    "curtain_control": ["窗帘", "遮阳", "隔热"],
    "security_alert":  ["安防", "布防", "入侵", "异常"],
}

# 未命中任何 goal 时的通用关键词
_FALLBACK_KEYWORDS: list[str] = ["用户", "习惯", "偏好"]


# ────────────────────── 数据结构 ──────────────────────


@dataclass
class _Chunk:
    """知识库中的最小检索单元（一个 Markdown 段落）"""
    source_file: str
    heading: str
    body: str


@dataclass
class KnowledgeBase:
    """
    本地 Markdown 知识库

    使用方式::

        kb = KnowledgeBase()
        kb.load_local_files()
        facts = kb.query_habits("bedroom_cooling")
    """
    knowledge_dir: str = "knowledge"
    top_k: int = 3
    _chunks: list[_Chunk] = field(default_factory=list, init=False, repr=False)

    # ──────────────── 加载引擎 ────────────────

    def load_local_files(self) -> None:
        """扫描 knowledge_dir 下所有 .md 文件，按 ## 标题拆分为 chunk 载入内存"""
        kb_path = Path(self.knowledge_dir)
        if not kb_path.exists():
            logger.warning("知识库目录不存在: %s", kb_path.resolve())
            return

        md_files = sorted(kb_path.glob("*.md"))
        if not md_files:
            logger.warning("知识库目录为空: %s", kb_path.resolve())
            return

        self._chunks.clear()

        for md_file in md_files:
            text = md_file.read_text(encoding="utf-8")
            chunks = self._split_by_heading(md_file.name, text)
            self._chunks.extend(chunks)
            logger.info(
                "已加载 %s → %d 个段落",
                md_file.name, len(chunks),
            )

        logger.info("知识库就绪 | 共 %d 个段落", len(self._chunks))

    @staticmethod
    def _split_by_heading(filename: str, text: str) -> list[_Chunk]:
        """按 Markdown 二级标题 (##) 切分文本为多个 chunk"""
        # 匹配 ## 开头的行作为分割点
        parts = re.split(r"(?m)^## ", text)
        chunks: list[_Chunk] = []

        for part in parts:
            part = part.strip()
            if not part:
                continue

            lines = part.split("\n", 1)
            heading = lines[0].strip().lstrip("# ").strip()
            body = lines[1].strip() if len(lines) > 1 else ""

            if not body:
                continue

            chunks.append(_Chunk(
                source_file=filename,
                heading=heading,
                body=body,
            ))

        return chunks

    # ──────────────── 检索方法 ────────────────

    def query_habits(self, intent_goal: str) -> str:
        """
        根据语义目标检索最相关的用户习惯段落。

        :param intent_goal: 语义目标，如 "bedroom_cooling"
        :return: 拼接好的事实文本（供注入 System Prompt）；无匹配时返回空串
        """
        if not self._chunks:
            logger.warning("知识库为空，无法检索")
            return ""

        keywords = GOAL_KEYWORD_MAP.get(intent_goal, _FALLBACK_KEYWORDS)
        logger.debug("检索关键词: %s → %s", intent_goal, keywords)

        scored: list[tuple[float, _Chunk]] = []
        for chunk in self._chunks:
            score = self._score_chunk(chunk, keywords)
            if score > 0:
                scored.append((score, chunk))

        # 按得分降序，取 Top-K
        scored.sort(key=lambda x: x[0], reverse=True)
        top_chunks = scored[: self.top_k]

        if not top_chunks:
            logger.info("未检索到与 '%s' 相关的知识段落", intent_goal)
            return ""

        result_parts: list[str] = []
        for rank, (score, chunk) in enumerate(top_chunks, 1):
            logger.info(
                "命中 #%d | 得分=%.1f | [%s] %s",
                rank, score, chunk.source_file, chunk.heading,
            )
            result_parts.append(f"【{chunk.heading}】\n{chunk.body}")

        return "\n\n".join(result_parts)

    @staticmethod
    def _score_chunk(chunk: _Chunk, keywords: list[str]) -> float:
        """
        计算单个 chunk 与关键词集合的匹配得分。

        评分策略：
          - 标题命中权重 ×3（标题是段落主题的强信号）
          - 正文命中权重 ×1
          - 最终得分 = 命中关键词数 / 总关键词数（归一化到 0~1 区间后 ×10）
        """
        full_text = chunk.heading + " " + chunk.body
        title_text = chunk.heading

        raw_score: float = 0.0
        for kw in keywords:
            if kw in title_text:
                raw_score += 3.0
            elif kw in full_text:
                raw_score += 1.0

        # 归一化：满分为每个关键词都在标题中命中（3 × len）
        max_possible = 3.0 * len(keywords) if keywords else 1.0
        return (raw_score / max_possible) * 10.0
