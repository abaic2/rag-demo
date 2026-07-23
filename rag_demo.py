# -*- coding: utf-8 -*-
"""
Fin Synagent - RAG 过程演示 Demo (面试学习版)
基于 Fin Synagent PDF 文档中的 RAG 知识检索流程构建
7 步流程: 文档分块 → 向量化 → 存入向量库 → 查询向量化 → 相似度检索Top-K → Prompt拼接 → LLM生成
面向面试学习者：每步附原理详解、代码示例、面试考察题
"""

import streamlit as st
import numpy as np
import json
import time
import hashlib
import re
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

# ============================================================
# 1. 知识库原始文档 (模拟 Fin Synagent 中的白酒行业知识库)
# ============================================================

KNOWLEDGE_DOCUMENTS = [
    {
        "source": "白酒行业分析报告 2026",
        "type": "Industry",
        "text": (
            "2026年白酒行业整体保持稳健增长，行业总营收同比增长4.3%。"
            "高端白酒市场份额持续扩大，次高端白酒竞争加剧。"
            "茅台、五粮液等头部品牌凭借品牌护城河和定价权，在消费升级趋势中持续受益。"
            "行业集中度进一步提升，CR5超过45%。"
            "中小酒企面临淘汰压力，行业出清加速。"
            "消费场景方面，商务宴请仍是高端白酒主要消费场景，占比约35%。"
            "礼品消费占比约25%，自饮场景占比约20%，宴席消费占比约20%。"
        )
    },
    {
        "source": "白酒行业分析报告 2026",
        "type": "Market",
        "text": (
            "高端白酒价格在2026年上半年保持稳定，飞天茅台批价维持在2500-2800元区间。"
            "五粮液普五批价稳定在950-1000元。"
            "次高端白酒价格出现分化，部分品牌因库存压力出现价格倒挂现象。"
            "剑南春、水井坊等次高端品牌批价出现5-10%下行。"
            "中秋、国庆等传统消费旺季对白酒价格有显著拉动作用，旺季批价通常上浮5-8%。"
            "电商平台白酒销售占比提升至12%，直播带货成为新增长点。"
        )
    },
    {
        "source": "白酒行业分析报告 2026",
        "type": "Valuation",
        "text": (
            "白酒板块估值处于近十年极低分位。"
            "贵州茅台动态PE约20倍，处于历史2%分位。"
            "五粮液PE约15倍，处于历史5%分位。"
            "泸州老窖PE约18倍，处于历史8%分位。"
            "头部白酒股息率显著提升，茅台股息率约3.5%，五粮液股息率约4.2%。"
            "从长期投资价值看，当前估值具备较高安全边际。"
            "对比海外烈酒公司，帝亚吉欧PE约22倍，保乐力加PE约18倍，国内白酒估值已具吸引力。"
        )
    },
    {
        "source": "白酒行业分析报告 2026",
        "type": "Risk",
        "text": (
            "白酒行业面临的主要风险包括以下几个方面。"
            "第一，消费降级导致高端白酒需求下降，经济下行期商务消费缩减。"
            "第二，库存周期波动，部分经销商库存高企，渠道库存可达3-4个月。"
            "第三，政策风险，消费税改革可能从生产环节转向批发零售环节，影响渠道利润。"
            "第四，人口结构变化，年轻消费者对白酒偏好下降，90后人均白酒消费量下降30%。"
            "第五，食品安全事件可能对品牌造成不可逆损害，历史上塑化剂事件曾导致行业大幅调整。"
        )
    },
    {
        "source": "白酒行业分析报告 2026",
        "type": "Investment",
        "text": (
            "针对不同投资者建议如下。"
            "保守型投资者可关注高端白酒龙头（茅台、五粮液），具备稳定分红和品牌护城河，年化回报预期8-12%。"
            "平衡型投资者可配置次高端成长标的（泸州老窖、山西汾酒），关注渠道扩张和产品结构升级，年化回报预期12-20%。"
            "激进型投资者可关注区域酒企的全国化扩张机会，如古井贡酒、迎驾贡酒等，但需注意波动风险。"
            "建议单只白酒股票仓位不超过组合的15%，行业总仓位不超过30%。"
        )
    },
    {
        "source": "茅台专题研究报告",
        "type": "Company",
        "text": (
            "贵州茅台2026年上半年营收同比增长15.8%，净利润同比增长18.3%。"
            "直销渠道占比提升至45%，i茅台APP贡献增量明显。"
            "茅台1935成为千元价格带大单品，系列酒增速超过主品牌。"
            "公司现金流充沛，资产负债率低于20%，具备持续高分红能力。"
            "产能方面，茅台酒基酒设计产能约5.6万吨/年，实际产能利用率超过95%。"
            "公司承诺未来三年分红率不低于75%，股息率有望提升至4%以上。"
        )
    },
    {
        "source": "五粮液专题研究报告",
        "type": "Company",
        "text": (
            "五粮液2026年营收增长稳健，普五动销良好，批价稳中有升。"
            "第八代五粮液完成市场导入，消费者认可度高。"
            "公司持续推进数字化营销转型，经销商体系优化。"
            "浓香型白酒龙头地位稳固，品牌价值持续提升。"
            "股东大会通过高分红方案，股东回报率行业领先。"
            "公司计划未来三年产能扩建30%，提升优质酒产能储备。"
        )
    },
    {
        "source": "白酒行业政策分析",
        "type": "Policy",
        "text": (
            "2026年白酒行业消费税改革方案正在讨论中。"
            "改革方向可能从生产环节征收转向批发或零售环节。"
            "若改革落地，短期内可能对白酒企业利润造成压力，但长期有利于行业规范发展。"
            "同时，国家对白酒行业出海给予政策支持，鼓励头部品牌拓展海外市场。"
            "海关总署将白酒出口退税率从9%提升至13%，利好出口导向型企业。"
            "另外，《白酒生产许可审查细则》修订版发布，对食品安全标准提出更高要求。"
        )
    },
    {
        "source": "白酒消费趋势报告",
        "type": "Consumption",
        "text": (
            "白酒消费呈现年轻化、品质化趋势。"
            "低度白酒和果酒等新品类增长迅速，吸引年轻消费者，低度酒市场年增速超过25%。"
            "线上线下融合趋势明显，电商渠道占比提升至12%。"
            "直播带货成为白酒营销新渠道，但价格体系管理面临挑战。"
            "商务消费仍是高端白酒主要场景，宴席消费在节假日集中释放。"
            "Z世代消费者偏好小瓶装、低度数、高颜值产品，推动产品创新。"
        )
    },
    {
        "source": "白酒行业竞争格局",
        "type": "Competition",
        "text": (
            "白酒行业竞争格局呈现一超多强态势。"
            "茅台以超高端定位独占鳌头，市值超过2万亿。"
            "五粮液紧随其后，浓香型白酒龙头地位稳固。"
            "浓香、酱香、清香三大香型各有龙头。"
            "区域酒企如洋河、古井贡酒在各自优势市场具备较强竞争力。"
            "行业并购整合加速，头部企业通过收购区域品牌实现全国化布局。"
            "近三年行业并购交易超过20起，总金额超过150亿。"
        )
    },
    {
        "source": "白酒行业出口分析",
        "type": "Export",
        "text": (
            "白酒出口持续增长，2026年上半年出口额同比增长12%。"
            "茅台在东南亚和欧洲市场拓展顺利，海外华人市场是主要消费群体。"
            "五粮液加大海外营销投入，在免税渠道表现突出。"
            "白酒国际化仍面临口味适配和文化传播挑战，但长期前景看好。"
            "目前白酒出口占总营收比例不足3%，国际化空间巨大。"
            "RCEP协定降低了亚太市场关税壁垒，利好白酒出口。"
        )
    },
    {
        "source": "白酒行业供应链分析",
        "type": "Supply",
        "text": (
            "白酒供应链以粮食采购、酿造生产、仓储陈化和渠道分销为核心环节。"
            "优质白酒需要3-5年以上的基酒陈化周期，产能扩展具有滞后性。"
            "上游粮食价格波动对中低端白酒成本影响较大，高粱价格2026年上涨8%。"
            "包材成本占比约15-20%，环保要求推动包装材料升级。"
            "数字化供应链管理成为行业趋势，部分企业引入区块链溯源系统。"
            "物流成本占比约5-8，冷链配送需求增长。"
        )
    },
]


# ============================================================
# 2. 文档分块 (Step 1: Document Chunking) — 语义分块
# ============================================================

@dataclass
class DocumentChunk:
    """知识库文档分块"""
    chunk_id: int
    text: str
    source: str
    doc_type: str
    industry_tag: str
    metadata: Dict


def split_sentences(text: str) -> List[str]:
    """将文本按句号、问号、叹号切分为句子列表"""
    # 按中文标点切分
    sentences = re.split(r'[。！？\n]', text)
    # 过滤空句并去除首尾空白
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def chunk_documents_semantic(
    documents: List[Dict],
    max_chunk_size: int = 80,
    overlap_sentences: int = 0,
) -> List[DocumentChunk]:
    """
    语义分块策略:
    1. 将每篇文档按句子切分
    2. 将相邻句子合并为 Chunk，直到达到 max_chunk_size
    3. 每块保留元数据：来源、类型、标签
    4. overlap_sentences: 块间重叠的句子数（滑动窗口）
    """
    chunks = []
    chunk_counter = 0

    for doc in documents:
        sentences = split_sentences(doc["text"])

        current_sentences = []
        current_length = 0

        for sent in sentences:
            if current_length + len(sent) > max_chunk_size and current_sentences:
                # 当前块已满，保存
                chunk_counter += 1
                chunk_text = "。".join(current_sentences) + "。"
                chunks.append(DocumentChunk(
                    chunk_id=chunk_counter,
                    text=chunk_text,
                    source=doc["source"],
                    doc_type=doc["type"],
                    industry_tag="白酒",
                    metadata={
                        "source": doc["source"],
                        "type": doc["type"],
                        "chunk_id": chunk_counter,
                        "industry": "白酒",
                        "char_count": len(chunk_text),
                        "sentence_count": len(current_sentences),
                        "doc_index": len(chunks),
                    },
                ))
                # 处理重叠
                if overlap_sentences > 0 and len(current_sentences) > overlap_sentences:
                    current_sentences = current_sentences[-overlap_sentences:]
                    current_length = sum(len(s) for s in current_sentences)
                else:
                    current_sentences = []
                    current_length = 0

            current_sentences.append(sent)
            current_length += len(sent)

        # 处理剩余句子
        if current_sentences:
            chunk_counter += 1
            chunk_text = "。".join(current_sentences) + "。"
            chunks.append(DocumentChunk(
                chunk_id=chunk_counter,
                text=chunk_text,
                source=doc["source"],
                doc_type=doc["type"],
                industry_tag="白酒",
                metadata={
                    "source": doc["source"],
                    "type": doc["type"],
                    "chunk_id": chunk_counter,
                    "industry": "白酒",
                    "char_count": len(chunk_text),
                    "sentence_count": len(current_sentences),
                    "doc_index": len(chunks),
                },
            ))

    return chunks


def chunk_documents_by_sentence(documents: List[Dict]) -> List[DocumentChunk]:
    """
    逐句分块策略: 每个句子单独作为一个 Chunk
    适用于需要细粒度检索的场景
    """
    chunks = []
    chunk_counter = 0

    for doc in documents:
        sentences = split_sentences(doc["text"])
        for sent in sentences:
            chunk_counter += 1
            chunks.append(DocumentChunk(
                chunk_id=chunk_counter,
                text=sent + "。",
                source=doc["source"],
                doc_type=doc["type"],
                industry_tag="白酒",
                metadata={
                    "source": doc["source"],
                    "type": doc["type"],
                    "chunk_id": chunk_counter,
                    "industry": "白酒",
                    "char_count": len(sent) + 1,
                    "sentence_count": 1,
                },
            ))
    return chunks


# ============================================================
# 3. 向量化 (Step 2: Embedding) — 模拟 embedding 过程
# ============================================================

KEYWORD_WEIGHTS = {
    "行业": 0.9, "增长": 0.8, "营收": 0.7, "市场": 0.7, "份额": 0.6,
    "集中度": 0.7, "竞争": 0.6, "格局": 0.6, "龙头": 0.7,
    "稳健": 0.6, "趋势": 0.5, "发展": 0.5, "出清": 0.6, "CR5": 0.7,
    "估值": 0.9, "PE": 0.9, "分位": 0.8, "股息": 0.8, "投资价值": 0.8,
    "安全边际": 0.7, "分红": 0.7, "回报": 0.6, "值得": 0.7,
    "低估": 0.7, "便宜": 0.6, "贵": 0.5, "帝亚吉欧": 0.5,
    "茅台": 0.9, "五粮液": 0.9, "净利润": 0.7,
    "直销": 0.6, "系列酒": 0.6, "品牌": 0.7, "护城河": 0.7,
    "贵州茅台": 0.9, "泸州老窖": 0.8, "山西汾酒": 0.8,
    "产能": 0.6, "基酒": 0.6, "分红率": 0.7,
    "风险": 0.9, "消费降级": 0.8, "库存": 0.7, "政策": 0.7,
    "消费税": 0.8, "人口": 0.6, "食品安全": 0.7, "危险": 0.6,
    "波动": 0.6, "压力": 0.5, "塑化剂": 0.6, "渠道": 0.5,
    "投资": 0.8, "建议": 0.7, "保守": 0.6, "平衡": 0.6, "激进": 0.6,
    "配置": 0.7, "关注": 0.5, "买入": 0.7, "持有": 0.6,
    "投资者": 0.7, "股票": 0.6, "标的": 0.6, "仓位": 0.6,
    "价格": 0.7, "批价": 0.8, "倒挂": 0.7, "旺季": 0.6,
    "飞天": 0.7, "普五": 0.7, "剑南春": 0.6, "水井坊": 0.6,
    "消费": 0.7, "年轻": 0.6, "电商": 0.6, "直播": 0.5, "商务": 0.6,
    "需求": 0.6, "场景": 0.5, "Z世代": 0.6, "低度": 0.5,
    "税改": 0.8, "出海": 0.6, "国际化": 0.6, "海外": 0.5,
    "退税": 0.6, "RCEP": 0.5,
    "供应链": 0.7, "陈化": 0.5, "成本": 0.6, "粮食": 0.5,
    "包材": 0.5, "区块链": 0.5, "物流": 0.5,
    "白酒": 0.6, "高端": 0.7, "次高端": 0.6, "区域": 0.5,
    "出口": 0.6, "分析": 0.5, "前景": 0.7, "现在": 0.5,
    "怎么": 0.4, "如何": 0.4, "怎么样": 0.4, "洋河": 0.5,
    "古井贡酒": 0.5, "迎驾贡酒": 0.5, "浓香": 0.5, "酱香": 0.5,
    "清香": 0.5, "市值": 0.6, "并购": 0.5, "宴请": 0.5,
    "礼品": 0.4, "自饮": 0.4, "宴席": 0.4,
}


def simple_text_embedding(text: str, dim: int = 128) -> np.ndarray:
    """
    模拟基于关键词权重的文本向量化 (Embedding)
    真实场景使用预训练 Embedding 模型 (如 BGE, text-embedding-ada-002)
    这里用关键词权重 + 字符级 bigram 特征构建语义向量用于演示
    """
    vector = np.zeros(dim, dtype=np.float32)

    # 1. 关键词级特征匹配 (主权重)
    for keyword, weight in KEYWORD_WEIGHTS.items():
        if keyword in text:
            idx = int(hashlib.md5(keyword.encode()).hexdigest(), 16) % dim
            vector[idx] += weight

    # 2. 字符级 bigram 特征
    for i in range(len(text) - 1):
        bigram = text[i:i+2]
        if bigram.strip():
            idx = int(hashlib.md5(("bg_" + bigram).encode()).hexdigest(), 16) % dim
            vector[idx] += 0.3

    # 3. 单字符特征
    for ch in text:
        if ch.strip():
            idx = int(hashlib.md5(("ch_" + ch).encode()).hexdigest(), 16) % dim
            vector[idx] += 0.05

    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm

    return vector


def embed_chunks(chunks: List[DocumentChunk]) -> List[Tuple[DocumentChunk, np.ndarray]]:
    """对所有文档块进行向量化"""
    embedded = []
    for chunk in chunks:
        vec = simple_text_embedding(chunk.text)
        embedded.append((chunk, vec))
    return embedded


# ============================================================
# 4. 向量数据库 (Step 3: Vector Database)
# ============================================================

class SimpleVectorDB:
    """模拟 Chroma 向量数据库"""

    def __init__(self, collection_name: str = "baijiu_knowledge"):
        self.collection_name = collection_name
        self.collection: List[Dict] = []

    def add(self, chunk: DocumentChunk, vector: np.ndarray):
        record = {
            "id": chunk.chunk_id,
            "vector": vector,
            "metadata": chunk.metadata,
            "text": chunk.text,
            "source": chunk.source,
            "doc_type": chunk.doc_type,
        }
        self.collection.append(record)

    def query(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict]:
        results = []
        for record in self.collection:
            sim = cosine_similarity(query_vector, record["vector"])
            results.append({**record, "similarity": sim})
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    def count(self) -> int:
        return len(self.collection)


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """计算余弦相似度: cos(θ) = (A·B) / (|A| × |B|)"""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


# ============================================================
# 5. 查询向量化 + 相似度检索 (Step 4 & 5)
# ============================================================

def retrieve_top_k(db: SimpleVectorDB, query: str, top_k: int = 5) -> List[Dict]:
    query_vec = simple_text_embedding(query)
    results = db.query(query_vec, top_k=top_k)
    return results


# ============================================================
# 6. Prompt 拼接 (Step 6: Prompt Assembly)
# ============================================================

SYSTEM_PROMPT = """你是一位专业的白酒行业投资分析师，回答问题需遵循以下规则：
1. 仅基于【参考知识】中的内容回答，不要编造信息
2. 回答需标注数据来源、财报、研报、新闻等引用
3. 涵盖基本面、风险、结论，同时兼顾散户与专业投资者的不同视角
4. 如果参考知识不足以回答问题，请明确说明信息不足
5. 保持客观、专业的分析风格"""

def build_prompt(query: str, retrieved_chunks: List[Dict]) -> str:
    references = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        references.append(
            f"{i}. 【来源：{chunk['source']} | 类型：{chunk['doc_type']} | 相似度：{chunk['similarity']:.2%}】\n"
            f"   {chunk['text']}"
        )
    references_text = "\n\n".join(references)
    prompt = f"""{SYSTEM_PROMPT}

【参考知识库】（RAG检索Top{len(retrieved_chunks)}结果）：
{references_text}

【用户原始问题】{query}"""
    return prompt


# ============================================================
# 7. LLM 生成 (Step 7: Generation) — 模拟生成
# ============================================================

def simulate_llm_generation(query: str, retrieved_chunks: List[Dict]) -> str:
    answer_parts = []

    if any(kw in query for kw in ["估值", "PE", "值不值得", "投资价值"]):
        answer_parts.append("**估值分析**\n")
        for chunk in retrieved_chunks[:4]:
            if chunk["doc_type"] in ["Valuation", "Company"]:
                answer_parts.append(f"- {chunk['text']}\n")

    if any(kw in query for kw in ["风险", "危险", "问题"]):
        answer_parts.append("\n**风险提示**\n")
        for chunk in retrieved_chunks:
            if chunk["doc_type"] == "Risk":
                answer_parts.append(f"- {chunk['text']}\n")

    if any(kw in query for kw in ["建议", "投资", "买", "配置"]):
        answer_parts.append("\n**投资建议**\n")
        for chunk in retrieved_chunks:
            if chunk["doc_type"] == "Investment":
                answer_parts.append(f"- {chunk['text']}\n")

    if not answer_parts:
        answer_parts.append("**行业分析**\n")
        for chunk in retrieved_chunks[:4]:
            answer_parts.append(f"- {chunk['text']}\n")

    answer_parts.append(f"\n**结论**\n")
    answer_parts.append(
        f"基于检索到的 {len(retrieved_chunks)} 条知识片段综合分析，"
        f"以上信息来自 {len(set(c['source'] for c in retrieved_chunks))} 个数据源。"
        f"建议投资者结合自身风险偏好做出决策。\n"
    )
    answer_parts.append(
        f"\n> 数据来源：{', '.join(set(c['source'] for c in retrieved_chunks))}"
    )
    return "".join(answer_parts)


# ============================================================
# 8. 面试题库
# ============================================================

INTERVIEW_QUESTIONS = {
    "chunking": [
        {
            "q": "RAG 中文档分块 (Chunking) 的常用策略有哪些？各有什么优缺点？",
            "a": "1) 固定长度分块：按字符数切分，简单但可能截断语义；\n2) 句子级分块：按句号切分，语义完整但块大小不均；\n3. 语义分块 (Semantic Chunking)：用 Embedding 相邻句子相似度动态切分，效果最好但计算成本高；\n4. 递归分块：先按段落，再按句子逐层切分，兼顾粒度和效率；\n5. 文档结构分块：按标题/章节切分，保持文档结构。"
        },
        {
            "q": "Chunk 大小如何选择？太大或太小有什么问题？",
            "a": "Chunk 太大：检索精度下降，一个 Chunk 包含多个主题导致噪声；Token 消耗大。\nChunk 太小：语义不完整，丢失上下文；检索结果碎片化，LLM 难以综合理解。\n一般推荐 256-512 tokens，需根据具体场景实验调优。金融/法律等高精度场景可用更小的块。"
        },
        {
            "q": "什么是 Chunk Overlap？为什么要设置重叠？",
            "a": "Overlap 是相邻块之间的重叠文本（如前后各重叠 50 tokens）。设置重叠的原因：\n1) 避免在关键信息边界处切断语义；\n2) 保证上下文连续性，检索到某个块时能获得前后信息；\n3) 提高检索鲁棒性。通常设置为 chunk_size 的 10-20%。"
        },
    ],
    "embedding": [
        {
            "q": "什么是 Embedding？为什么 RAG 需要向量化？",
            "a": "Embedding 是将文本映射为固定维度的稠密向量，使语义相近的文本在向量空间中距离更近。\nRAG 需要向量化的原因：\n1) 计算机无法直接比较文本语义，需要数值化表示；\n2) 向量化后可通过余弦相似度等数学方法高效计算语义相似性；\n3) 向量数据库支持 ANN 近似最近邻检索，实现毫秒级检索。"
        },
        {
            "q": "常见的 Embedding 模型有哪些？如何选择？",
            "a": "开源模型：BGE (中文效果好)、E5、GTE、Sentence-BERT。\n商业模型：OpenAI text-embedding-ada-002 / text-embedding-3、Cohere Embed。\n选择依据：\n1) 语言支持：中文场景选 BGE、M3E；\n2) 维度：768/1024/1536，维度越高表达力越强但计算成本越高；\n3) MTEB 排行榜表现；\n4) 部署方式：本地 vs API。"
        },
        {
            "q": "Embedding 维度高低有什么影响？",
            "a": "高维度 (如 1536)：语义表达能力强，精度高，但存储和计算成本大。\n低维度 (如 384)：效率高，存储小，但语义表达能力有限。\n实践中需要平衡精度和性能。可以使用降维技术 (如 PCA、Matryoshka Representation) 在保持大部分信息的前提下减少维度。"
        },
    ],
    "vectordb": [
        {
            "q": "向量数据库和传统关系型数据库有什么区别？",
            "a": "传统数据库 (MySQL/PostgreSQL)：基于精确匹配和范围查询，适合结构化数据。\n向量数据库 (Chroma/Pinecone/Weaviate)：基于相似度检索，适合语义匹配。\n核心区别：\n1) 查询方式：精确匹配 vs 近似最近邻 (ANN)；\n2) 索引结构：B+ Tree vs HNSW/IVF；\n3) 检索结果：确定性的 vs 概率性的（返回最相似的 K 个）。"
        },
        {
            "q": "常见的 ANN (近似最近邻) 检索算法有哪些？",
            "a": "1) HNSW (Hierarchical Navigable Small World)：图结构，查询速度快、精度高，是当前主流方案；\n2) IVF (Inverted File Index)：聚类倒排，先找簇再找近邻，适合大规模数据；\n3) LSH (Locality-Sensitive Hashing)：局部敏感哈希，速度快但精度较低；\n4) PQ (Product Quantization)：乘积量化，压缩向量减少内存；\n5) 通常组合使用：如 IVF+PQ、HNSW+PQ。"
        },
        {
            "q": "Chroma、Pinecone、Weaviate、Milvus 各有什么特点？",
            "a": "Chroma：轻量级，适合开发原型和中小规模数据，Python 原生集成。\nPinecone：全托管云服务，无需运维，适合生产环境，但成本较高。\nWeaviate：支持混合检索 (向量+关键词)，内置向量化模块。\nMilvus：开源分布式，支持十亿级向量，适合大规模生产部署。\nFAISS：Facebook 开源库，非数据库，纯检索引擎，性能极高。"
        },
    ],
    "retrieval": [
        {
            "q": "为什么用余弦相似度而不是欧氏距离？",
            "a": "余弦相似度衡量向量方向（角度），不受向量模长影响，适合文本语义匹配。\n欧氏距离衡量绝对距离，受向量模长影响。\n在文本 Embedding 中，我们关心的是语义方向是否一致，而非绝对数值差异。\n另外余弦相似度取值 [-1, 1]，便于解释和阈值设定。\n注意：如果 Embedding 已归一化 (L2 Norm)，余弦相似度等价于点积。"
        },
        {
            "q": "Top-K 中 K 值如何选择？太大太小有什么影响？",
            "a": "K 太小：可能漏掉相关信息，召回率低。\nK 太大：引入噪声，Prompt 过长导致 LLM 注意力分散，Token 成本增加。\n一般推荐 K=3~10，需要根据具体场景实验。\n可以结合相似度阈值过滤：只保留相似度 > 0.5 的结果。\n也可以用 Reranker 对 Top-K 结果重排序，提升精度。"
        },
        {
            "q": "什么是混合检索 (Hybrid Search)？为什么要用？",
            "a": "混合检索 = 向量语义检索 + 关键词检索 (BM25)。\n向量检索擅长理解语义相似性，但可能遗漏精确匹配的关键词。\nBM25 擅长精确关键词匹配，但不理解语义。\n混合检索结合两者优势：用 BM25 保证精确匹配召回，用向量检索补充语义相关结果。\n最终用 RRF (Reciprocal Rank Fusion) 或加权融合两种排序。"
        },
    ],
    "prompt": [
        {
            "q": "Prompt Engineering 的核心原则是什么？",
            "a": "1) 角色设定 (Role)：明确模型身份（如「你是白酒行业分析师」）；\n2) 任务描述 (Task)：清晰说明要做什么；\n3) 上下文 (Context)：提供背景信息和约束条件；\n4) 约束条件 (Constraints)：规定格式、长度、禁止事项；\n5) 输出格式 (Format)：指定输出结构（如 JSON、Markdown）；\n6) Few-shot 示例：提供参考回答模板。\nRAG 场景下，关键是如何将检索结果有效组织进 Prompt。"
        },
        {
            "q": "RAG 中 Prompt 拼接有哪些最佳实践？",
            "a": "1) 明确标注检索结果来源和可信度；\n2) 指示模型「仅基于参考知识回答」，减少幻觉；\n3) 按相关性排序检索结果，最重要的放前面；\n4) 控制总 Prompt 长度在模型上下文窗口内 (如 4K~8K tokens)；\n5) 加入「如果信息不足请说明」的指令；\n6) 使用结构化格式 (如 JSON、编号列表) 组织参考知识。"
        },
    ],
    "generation": [
        {
            "q": "RAG 如何减少大模型幻觉 (Hallucination)？",
            "a": "1) 提供事实依据：检索到的知识作为「事实基础」约束生成；\n2) Prompt 中明确要求「仅基于参考知识回答」；\n3) 加入「如果信息不足请说明」指令，让模型拒绝而非编造；\n4) 使用引用标注，要求模型标注信息来源；\n5) 后处理校验：用 Verify Agent 检查生成内容与检索结果是否一致；\n6) 温度参数调低 (temperature=0.1~0.3)，减少随机性。\n但注意：RAG 不能100%消除幻觉，仍需人工或验证 Agent 校验。"
        },
        {
            "q": "RAG 和 Fine-tuning (微调) 有什么区别？什么时候用哪个？",
            "a": "RAG：注入知识，不改模型参数。适合知识频繁更新、需要溯源、数据量大的场景。\nFine-tuning：调整模型参数，改变模型行为。适合调整输出风格、格式、领域语言习惯。\n主要区别：\n1) 知识更新：RAG 可实时更新，Fine-tuning 需重新训练；\n2) 成本：RAG 推理时多一步检索，Fine-tuning 训练成本高；\n3) 可解释性：RAG 可溯源，Fine-tuning 黑盒；\n4) 最佳实践：两者可结合，先 Fine-tune 适配领域，再用 RAG 注入知识。\nFin Synagent 就是先用 SFT 微调白酒领域模型，再用 RAG 检索知识库。"
        },
        {
            "q": "如何评估 RAG 系统的效果？",
            "a": "从三个维度评估：\n1) 检索质量：召回率 (Recall)、精确率 (Precision)、MRR、NDCG；\n2) 生成质量：忠实度 (Faithfulness，回答是否基于检索结果)、相关性 (Relevance)、准确性；\n3) 端到端效果：用户满意度、回答完整性、幻觉率。\n常用框架：RAGAS (自动化评估)、TruLens、LangChain Evaluation。\n也可以用 AI as Judge：让另一个 LLM 评估 RAG 输出质量。\nFin Synagent 中用 AI 自动评判 + 人工抽检双维度评估。"
        },
    ],
}


# ============================================================
# 9. Streamlit UI
# ============================================================

st.set_page_config(
    page_title="RAG 过程演示 - 面试学习版",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- 自定义 CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a5276;
        text-align: center;
        padding: 10px 0;
    }
    .step-card {
        background: #f8f9fa;
        border-left: 4px solid #2e86c1;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
    }
    .step-number {
        display: inline-block;
        background: #d6eaf8;
        color: #1a1a1a;
        width: 30px;
        height: 30px;
        line-height: 30px;
        text-align: center;
        border-radius: 50%;
        font-weight: bold;
        margin-right: 8px;
        font-size: 0.95rem;
        border: 1px solid #aed6f1;
    }
    .chunk-box {
        background: #eaf2f8;
        border: 1px solid #aed6f1;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.9rem;
        color: #1a1a1a;
    }
    .vector-viz {
        font-family: monospace;
        font-size: 0.72rem;
        color: #333333;
        background: #f0f0f0;
        padding: 6px 10px;
        border-radius: 4px;
        display: inline-block;
    }
    .similarity-high { color: #1e8449; font-weight: bold; }
    .similarity-mid  { color: #b9770e; font-weight: bold; }
    .similarity-low  { color: #cb4335; }
    .prompt-box {
        background: #f5f5f5;
        color: #1a1a1a;
        padding: 16px;
        border-radius: 8px;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.82rem;
        line-height: 1.6;
        white-space: pre-wrap;
        max-height: 450px;
        overflow-y: auto;
        border: 1px solid #ddd;
    }
    .answer-box {
        background: #fefcf5;
        border: 1px solid #f0e6c0;
        border-radius: 8px;
        padding: 16px;
        line-height: 1.8;
        color: #1a1a1a;
    }
    .answer-box p, .answer-box li, .answer-box ul, .answer-box ol {
        color: #1a1a1a !important;
    }
    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 4px;
    }
    .tag-industry    { background: #d4efdf; color: #1e8449; }
    .tag-company     { background: #d6eaf8; color: #2471a3; }
    .tag-risk        { background: #fadbd8; color: #cb4335; }
    .tag-valuation   { background: #fdebd0; color: #d35400; }
    .tag-investment  { background: #e8daef; color: #7d3c98; }
    .tag-default     { background: #f2f3f4; color: #566573; }
    .interview-box {
        background: #fef9e7;
        border: 1px solid #f5cba7;
        border-left: 4px solid #e67e22;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin: 8px 0;
    }
    .interview-q {
        font-weight: bold;
        color: #1a1a1a;
        font-size: 0.92rem;
        margin-bottom: 6px;
    }
    .interview-a {
        color: #2c3e50;
        font-size: 0.85rem;
        line-height: 1.7;
        white-space: pre-wrap;
    }
    .code-block {
        background: #f5f5f5;
        color: #1a1a1a;
        padding: 14px;
        border-radius: 8px;
        font-family: 'Consolas', monospace;
        font-size: 0.8rem;
        line-height: 1.5;
        overflow-x: auto;
        white-space: pre;
        border: 1px solid #ddd;
    }
    .concept-box {
        background: #eafaf1;
        border: 1px solid #abebc6;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #1a1a1a;
    }
    .formula-box {
        background: #f4ecf7;
        border: 1px solid #d7bde2;
        border-radius: 8px;
        padding: 10px 16px;
        margin: 8px 0;
        font-family: 'Consolas', monospace;
        font-size: 0.85rem;
        color: #1a1a1a;
    }
    /* === 全局强制：所有背景浅色，所有文字黑色 === */
    .stMarkdown p, .stMarkdown li, .stMarkdown span, .stMarkdown strong,
    .stMarkdown td, .stMarkdown th, .stMarkdown label {
        color: #1a1a1a !important;
    }
    /* 代码块：浅灰背景 + 黑字 */
    .stMarkdown pre, .stMarkdown pre code, .stMarkdown code,
    section[data-testid="stCode"] pre, section[data-testid="stCode"] code,
    .stCodeBlock pre, .stCodeBlock code {
        color: #1a1a1a !important;
        background: #f5f5f5 !important;
    }
    .stMarkdown pre {
        background: #f5f5f5 !important;
        border: 1px solid #ddd !important;
    }
    .stMarkdown pre code {
        background: #f5f5f5 !important;
    }
    /* Streamlit 代码块容器 */
    section[data-testid="stCodeBlock"], div[data-testid="stCodeBlock"] {
        background: #f5f5f5 !important;
    }
    section[data-testid="stCodeBlock"] pre,
    div[data-testid="stCodeBlock"] pre {
        background: #f5f5f5 !important;
        color: #1a1a1a !important;
    }
    /* 所有 pre 和 code 元素兜底 */
    pre, pre code, code, pre span, code span {
        color: #1a1a1a !important;
    }
    pre {
        background: #f5f5f5 !important;
    }
    /* prompt-box 浅色背景配黑字 */
    .prompt-box {
        background: #f5f5f5;
        color: #1a1a1a;
        padding: 16px;
        border-radius: 8px;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.82rem;
        line-height: 1.6;
        white-space: pre-wrap;
        max-height: 450px;
        overflow-y: auto;
        border: 1px solid #ddd;
    }
    .prompt-box * {
        color: #1a1a1a !important;
    }
</style>
""", unsafe_allow_html=True)


# === 标题区 ===
st.markdown('<div class="main-header">RAG 过程演示 — 面试学习版</div>', unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#7f8c8d;'>"
    "Retrieval-Augmented Generation 全流程可视化 · 白酒行业投资知识库 · 每步附面试题"
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

# === 侧边栏 ===
st.sidebar.markdown("### ⚙️ RAG 参数配置")

# 分块策略选择
chunk_strategy = st.sidebar.selectbox(
    "分块策略",
    ["语义分块 (max=80字)", "语义分块 (max=120字)", "逐句分块"],
    help="选择文档分块策略"
)

top_k = st.sidebar.slider("检索数量 Top-K", min_value=1, max_value=15, value=5, step=1,
                           help="从向量库中检索最相似的 K 个知识片段")

st.sidebar.markdown("---")
st.sidebar.markdown("#### 📚 知识库文档")
st.sidebar.info(f"共 {len(KNOWLEDGE_DOCUMENTS)} 篇原始文档")

st.sidebar.markdown("---")
st.sidebar.markdown("#### 🔄 RAG 7 步流程")
steps_list = [
    "文档分块 (Chunking)",
    "向量化 (Embedding)",
    "存入向量数据库",
    "查询向量化 (Query Embedding)",
    "相似度检索 Top-K",
    "Prompt 拼接",
    "LLM 生成答案",
]
for i, step in enumerate(steps_list, 1):
    st.sidebar.markdown(f"**{i}.** {step}")

st.sidebar.markdown("---")
st.sidebar.markdown("#### 📝 面试题统计")
total_q = sum(len(v) for v in INTERVIEW_QUESTIONS.values())
st.sidebar.success(f"共 {total_q} 道面试题，覆盖 6 个核心知识点")


# === 初始化知识库 ===
@st.cache_resource
def init_knowledge_base(_strategy: str, _max_size: int):
    if "逐句" in _strategy:
        chunks = chunk_documents_by_sentence(KNOWLEDGE_DOCUMENTS)
    else:
        chunks = chunk_documents_semantic(KNOWLEDGE_DOCUMENTS, max_chunk_size=_max_size)
    embedded = embed_chunks(chunks)
    db = SimpleVectorDB(collection_name="baijiu_knowledge")
    for chunk, vec in embedded:
        db.add(chunk, vec)
    return chunks, embedded, db


# 解析策略
if "逐句" in chunk_strategy:
    max_size = 0
elif "120" in chunk_strategy:
    max_size = 120
else:
    max_size = 80

chunks, embedded, db = init_knowledge_base(chunk_strategy, max_size)


# === Tab 布局 ===
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 全流程演示",
    "📚 知识库管理",
    "🔍 向量检索",
    "📝 面试题集",
    "💡 RAG 原理",
])


# ----------------------------------------------------------
# Tab 1: 全流程演示
# ----------------------------------------------------------
with tab1:
    st.markdown("### 🏠 RAG 全流程交互演示")
    st.markdown(
        "输入一个白酒行业投资问题，逐步观看 RAG 从知识库检索信息并生成回答的完整过程。"
        "每个步骤附带 **原理说明**、**代码示例** 和 **面试考察题**。"
    )

    example_queries = [
        "白酒行业现在值得投资吗？",
        "贵州茅台的估值水平如何？",
        "白酒行业有哪些主要风险？",
        "五粮液的投资前景怎么样？",
        "保守型投资者应该怎么配置白酒股票？",
    ]

    col_q1, col_q2 = st.columns([4, 1])
    with col_q1:
        user_query = st.text_input(
            "💬 输入你的问题：",
            value=example_queries[0],
            placeholder="例如：白酒行业现在值得投资吗？",
        )
    with col_q2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        run_btn = st.button("🚀 执行 RAG 流程", type="primary", use_container_width=True)

    st.markdown("**快速示例：**")
    eq_cols = st.columns(len(example_queries))
    for i, (col, q) in enumerate(zip(eq_cols, example_queries)):
        if col.button(q, key=f"eq_{i}", use_container_width=True):
            user_query = q
            run_btn = True

    if run_btn and user_query.strip():
        st.markdown("---")
        st.markdown("### 🔄 RAG 执行过程")

        # ========== Step 1: 文档分块 ==========
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown('<span class="step-number">1</span><b>文档分块 (Chunking)</b>', unsafe_allow_html=True)

        st.markdown("**原理：** 将知识库文档按语义切分为文本块 (Chunk)，保持语义完整性，每块附加元数据。")
        st.markdown(
            f"当前策略：**{chunk_strategy}** | "
            f"原始文档 {len(KNOWLEDGE_DOCUMENTS)} 篇 → "
            f"分块后 **{len(chunks)} 个 Chunk**"
        )

        # 分块策略对比
        with st.expander("📖 分块策略说明"):
            st.markdown("""
            | 策略 | 原理 | 优点 | 缺点 |
            |------|------|------|------|
            | 固定长度分块 | 按固定字符数切分 | 实现简单 | 可能截断语义 |
            | 句子级分块 | 按句号切分 | 语义完整 | 块大小不均 |
            | 语义分块 | 按主题语义合并 | 检索精度高 | 计算成本较高 |
            | 递归分块 | 段落→句子逐层切分 | 兼顾粒度与效率 | 实现较复杂 |
            """)

        # 代码示例
        with st.expander("💻 代码示例"):
            st.markdown(f"""```python
# 语义分块核心逻辑
def chunk_documents_semantic(documents, max_chunk_size={max_size}):
    chunks = []
    for doc in documents:
        # 1. 按句号切分句子
        sentences = split_sentences(doc["text"])
        # 2. 合并相邻句子直到达到 max_chunk_size
        current_sentences = []
        current_length = 0
        for sent in sentences:
            if current_length + len(sent) > max_chunk_size and current_sentences:
                # 保存当前块
                chunk_text = "。".join(current_sentences) + "。"
                chunks.append(chunk_text)
                current_sentences = []
                current_length = 0
            current_sentences.append(sent)
            current_length += len(sent)
        # 处理剩余句子
        if current_sentences:
            chunks.append("。".join(current_sentences) + "。")
    return chunks
```""")

        # 查看所有分块
        with st.expander(f"📄 查看全部 {len(chunks)} 个文档块"):
            for chunk in chunks:
                tag_class = {
                    "Industry": "tag-industry", "Company": "tag-company",
                    "Risk": "tag-risk", "Valuation": "tag-valuation",
                    "Investment": "tag-investment",
                }.get(chunk.doc_type, "tag-default")
                st.markdown(
                    f'<div class="chunk-box">'
                    f'<span class="tag {tag_class}">{chunk.doc_type}</span>'
                    f' <span class="tag tag-default">ID:{chunk.chunk_id}</span>'
                    f' <span class="tag tag-default">{chunk.source}</span>'
                    f' <span class="tag tag-default">{chunk.metadata["char_count"]}字</span>'
                    f' <span class="tag tag-default">{chunk.metadata.get("sentence_count", "?")}句</span><br>'
                    f'{chunk.text}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # 面试题
        for iq in INTERVIEW_QUESTIONS["chunking"]:
            with st.expander(f"📝 面试题：{iq['q'][:30]}..."):
                st.markdown(f'<div class="interview-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-q">Q: {iq["q"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-a">{iq["a"]}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ========== Step 2: 向量化 ==========
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown('<span class="step-number">2</span><b>向量化 (Embedding)</b>', unsafe_allow_html=True)

        st.markdown("**原理：** 使用 Embedding 模型将每个文本块编码为固定维度的稠密向量，语义相近的文本在向量空间中距离更近。")
        st.markdown(
            f"将 {len(chunks)} 个文档块逐一编码为 {embedded[0][1].shape[0]} 维语义向量。"
        )

        # 概念说明
        st.markdown('<div class="concept-box">', unsafe_allow_html=True)
        st.markdown("""
        **Embedding 的本质：** 将文本从「离散符号空间」映射到「连续向量空间」。
        - 输入：自然语言文本（如「茅台估值偏低」）
        - 输出：固定维度的浮点数向量（如 [0.12, -0.33, 0.87, ...]）
        - 关键特性：语义相近的文本 → 向量距离近；语义无关的文本 → 向量距离远
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        # 代码示例
        with st.expander("💻 代码示例"):
            st.markdown("""```python
# 真实场景使用预训练 Embedding 模型
from sentence_transformers import SentenceTransformer

# 加载中文 Embedding 模型 (BGE)
model = SentenceTransformer('BAAI/bge-large-zh-v1.5')

# 对文档块进行向量化
chunk_text = "茅台动态PE约20倍，处于历史2%分位"
embedding = model.encode(chunk_text)  # → 1024维向量

# 向量示例
print(embedding.shape)  # (1024,)
print(embedding[:8])    # [ 0.023, -0.145, 0.087, ...]

# 本 Demo 使用关键词权重模拟向量化过程
# 真实场景请使用 BGE / text-embedding-ada-002 等模型
```""")

        # 向量示例
        with st.expander("🔢 查看向量示例"):
            for idx in range(min(3, len(embedded))):
                sample_chunk, sample_vec = embedded[idx]
                vec_str = ", ".join([f"{v:.3f}" for v in sample_vec[:12]])
                st.markdown(
                    f'<div class="vector-viz">'
                    f'Chunk #{sample_chunk.chunk_id} → [{vec_str}, ...] '
                    f'(dim={len(sample_vec)})'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.caption(f"「{sample_chunk.text[:50]}...」→ {len(sample_vec)} 维向量")
                st.markdown("")

        # 面试题
        for iq in INTERVIEW_QUESTIONS["embedding"]:
            with st.expander(f"📝 面试题：{iq['q'][:30]}..."):
                st.markdown(f'<div class="interview-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-q">Q: {iq["q"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-a">{iq["a"]}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ========== Step 3: 存入向量数据库 ==========
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown('<span class="step-number">3</span><b>存入向量数据库 (Vector DB)</b>', unsafe_allow_html=True)

        st.markdown("**原理：** 将向量及元数据存入向量数据库，支持高效的近似最近邻 (ANN) 检索。")
        st.markdown(
            f"已存入模拟 Chroma 向量数据库，集合名：`{db.collection_name}`，"
            f"共 **{db.count()}** 条记录。"
        )

        # 概念说明
        st.markdown('<div class="concept-box">', unsafe_allow_html=True)
        st.markdown("""
        **向量数据库 vs 传统数据库：**
        - 传统数据库：精确匹配查询（`WHERE name = '茅台'`）
        - 向量数据库：相似度检索（找到与查询向量最相似的 K 个向量）
        - 底层索引：HNSW (图结构) / IVF (聚类倒排) / LSH (哈希)
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        # 代码示例
        with st.expander("💻 代码示例"):
            st.markdown("""```python
# 真实场景使用 Chroma 向量数据库
import chromadb

# 创建/连接向量数据库
client = chromadb.PersistentClient(path="./vector_db")
collection = client.create_collection("baijiu_knowledge")

# 插入文档块及其向量
collection.add(
    ids=["chunk_1", "chunk_2", ...],
    documents=["茅台PE约20倍...", "五粮液营收增长..."],
    embeddings=[[0.12, -0.33, ...], [0.45, 0.21, ...]],
    metadatas=[{"source": "茅台研报", "type": "Company"}, ...]
)
```""")

        # 数据库记录
        with st.expander(f"🗄️ 查看向量数据库记录 (前5条)"):
            for record in db.collection[:5]:
                st.json({
                    "id": record["id"],
                    "source": record["source"],
                    "type": record["doc_type"],
                    "text_preview": record["text"][:60] + "...",
                    "vector_dim": len(record["vector"]),
                    "metadata": record["metadata"],
                })

        # 面试题
        for iq in INTERVIEW_QUESTIONS["vectordb"]:
            with st.expander(f"📝 面试题：{iq['q'][:30]}..."):
                st.markdown(f'<div class="interview-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-q">Q: {iq["q"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-a">{iq["a"]}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ========== Step 4: 查询向量化 ==========
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown('<span class="step-number">4</span><b>查询向量化 (Query Embedding)</b>', unsafe_allow_html=True)

        st.markdown("**原理：** 用同一个 Embedding 模型将用户的自然语言问题编码为查询向量。")
        st.markdown("**关键点：** 查询和文档必须使用相同的 Embedding 模型，确保它们在同一向量空间中。")

        query_vec = simple_text_embedding(user_query)
        qv_str = ", ".join([f"{v:.3f}" for v in query_vec[:12]])
        st.markdown(
            f'<div class="vector-viz">'
            f'Query: "{user_query}" → [{qv_str}, ...]'
            f'</div>',
            unsafe_allow_html=True,
        )

        # 代码示例
        with st.expander("💻 代码示例"):
            st.markdown(f"""```python
# 查询向量化 (与文档使用同一模型)
query = "{user_query}"
query_vector = model.encode(query)

# 注意: 必须和文档块用同一个 Embedding 模型
# 否则查询向量和文档向量不在同一空间, 检索无意义
```""")

        # 面试题
        st.markdown('<div class="concept-box">', unsafe_allow_html=True)
        st.markdown("""
        **面试要点：** 为什么查询和文档必须用同一个 Embedding 模型？
        因为不同模型的向量空间不同，就像用不同坐标系度量距离——结果毫无意义。
        这也是为什么生产环境中 Embedding 模型一旦确定就不易更换的原因。
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ========== Step 5: 相似度检索 ==========
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown(f'<span class="step-number">5</span><b>相似度检索 Top-{top_k} (Retrieval)</b>', unsafe_allow_html=True)

        st.markdown("**原理：** 计算查询向量与知识库中所有向量的余弦相似度，返回最相关的 K 个文档块。")

        # 公式
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.markdown("""
        余弦相似度公式:  cos(θ) = (A · B) / (|A| × |B|)

        其中:
          A · B   = 向量点积 (对应元素相乘再求和)
          |A|     = 向量 A 的模长 (L2 范数)
          |B|     = 向量 B 的模长 (L2 范数)
          cos(θ)  ∈ [-1, 1], 越接近 1 表示越相似
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        with st.spinner("正在检索向量库..."):
            time.sleep(0.5)
            retrieved = retrieve_top_k(db, user_query, top_k=top_k)

        for i, result in enumerate(retrieved, 1):
            sim = result["similarity"]
            if sim >= 0.7:
                sim_class = "similarity-high"
                sim_emoji = "🟢"
            elif sim >= 0.4:
                sim_class = "similarity-mid"
                sim_emoji = "🟡"
            else:
                sim_class = "similarity-low"
                sim_emoji = "🔴"

            tag_class = {
                "Industry": "tag-industry", "Company": "tag-company",
                "Risk": "tag-risk", "Valuation": "tag-valuation",
                "Investment": "tag-investment",
            }.get(result["doc_type"], "tag-default")

            st.markdown(
                f'<div class="chunk-box">'
                f'<b>#{i}</b> {sim_emoji} '
                f'<span class="{sim_class}">相似度: {sim:.2%}</span> '
                f'<span class="tag {tag_class}">{result["doc_type"]}</span>'
                f'<span class="tag tag-default">{result["source"]}</span>'
                f'<span class="tag tag-default">Chunk ID:{result["id"]}</span><br>'
                f'{result["text"]}'
                f'</div>',
                unsafe_allow_html=True,
            )

        # 代码示例
        with st.expander("💻 代码示例"):
            st.markdown(f"""```python
# 余弦相似度计算
import numpy as np

def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    return dot_product / (norm1 * norm2)

# 检索 Top-K
def retrieve_top_k(db, query_vector, k={top_k}):
    results = []
    for record in db.collection:
        sim = cosine_similarity(query_vector, record["vector"])
        results.append({{**record, "similarity": sim}})
    # 按相似度降序排序
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:k]  # 返回 Top-K

# Chroma 实际查询方式
# results = collection.query(
#     query_embeddings=[query_vector],
#     n_results=5
# )
```""")

        # 面试题
        for iq in INTERVIEW_QUESTIONS["retrieval"]:
            with st.expander(f"📝 面试题：{iq['q'][:30]}..."):
                st.markdown(f'<div class="interview-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-q">Q: {iq["q"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-a">{iq["a"]}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ========== Step 6: Prompt 拼接 ==========
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown('<span class="step-number">6</span><b>Prompt 拼接 (Assembly)</b>', unsafe_allow_html=True)

        st.markdown("**原理：** 将系统指令 + 检索到的 Top-K 知识片段 + 用户原始问题拼接为完整 Prompt，输入给 LLM。")

        # Prompt 结构说明
        st.markdown('<div class="concept-box">', unsafe_allow_html=True)
        st.markdown("""
        **RAG Prompt 三段式结构：**
        1. **系统指令 (System Prompt)** — 定义角色、规则、约束
        2. **参考知识 (Context)** — RAG 检索到的 Top-K 文档块（标注来源和相似度）
        3. **用户问题 (Query)** — 用户的原始问题
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        full_prompt = build_prompt(user_query, retrieved)
        with st.expander("📄 查看完整 Prompt", expanded=True):
            st.markdown(f'<div class="prompt-box">{full_prompt}</div>', unsafe_allow_html=True)

        # 代码示例
        with st.expander("💻 代码示例"):
            st.markdown("""```python
# Prompt 拼接
def build_prompt(query, retrieved_chunks):
    # 1. 系统指令
    system_prompt = "你是专业白酒行业投资分析师..."

    # 2. 组织检索结果
    references = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        references.append(
            f"{i}. [来源:{chunk['source']}] "
            f"[相似度:{chunk['similarity']:.2%}]"
            f"   {chunk['text']}"
        )
    context = "\\n\\n".join(references)

    # 3. 拼接完整 Prompt
    prompt = (
        f"{system_prompt}\\n"
        f"【参考知识库】RAG检索Top{len(retrieved_chunks)}结果：\\n"
        f"{context}\\n"
        f"【用户问题】{query}"
    )

    return prompt
```""")

        # 面试题
        for iq in INTERVIEW_QUESTIONS["prompt"]:
            with st.expander(f"📝 面试题：{iq['q'][:30]}..."):
                st.markdown(f'<div class="interview-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-q">Q: {iq["q"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-a">{iq["a"]}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ========== Step 7: LLM 生成 ==========
        st.markdown('<div class="step-card">', unsafe_allow_html=True)
        st.markdown('<span class="step-number">7</span><b>LLM 生成答案 (Generation)</b>', unsafe_allow_html=True)

        st.markdown("**原理：** LLM 基于 Prompt（包含检索到的知识）生成专业、准确、有依据的回答。")
        st.markdown("**RAG 的核心价值：** 让 LLM 「有据可依」地回答，而非凭记忆编造，有效减少幻觉。")

        # 概念
        st.markdown('<div class="concept-box">', unsafe_allow_html=True)
        st.markdown("""
        **生成阶段的关键设计：**
        1. 温度参数 (temperature) 设低 (0.1~0.3)，减少随机性
        2. Prompt 中明确要求「仅基于参考知识回答」
        3. 要求模型标注信息来源
        4. 加入「如果信息不足请说明」指令
        5. 可用后处理校验 (Verify Agent) 检查生成与检索结果的一致性
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        with st.spinner("LLM 正在基于检索知识生成回答..."):
            time.sleep(1.0)
            answer = simulate_llm_generation(user_query, retrieved)

        st.markdown("**生成结果：**")
        st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

        # 代码示例
        with st.expander("💻 代码示例"):
            st.markdown("""```python
# 真实场景调用 LLM (以 OpenAI API 为例)
from openai import OpenAI

client = OpenAI()

response = client.chat.completions.create(
    model="gpt-4",
    temperature=0.2,  # 低温度，减少幻觉
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": full_prompt},
    ]
)

answer = response.choices[0].message.content

# Fin Synagent 中使用微调后的白酒行业大模型
# 模型 = 基础模型 + LoRA微调权重 + RAG知识检索
```""")

        # 面试题
        for iq in INTERVIEW_QUESTIONS["generation"]:
            with st.expander(f"📝 面试题：{iq['q'][:30]}..."):
                st.markdown(f'<div class="interview-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-q">Q: {iq["q"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-a">{iq["a"]}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        st.success(f"✅ RAG 流程完成！7 个步骤，检索 {len(retrieved)} 条知识，生成投资分析回答。")

    elif run_btn:
        st.warning("请输入问题后再执行。")


# ----------------------------------------------------------
# Tab 2: 知识库管理
# ----------------------------------------------------------
with tab2:
    st.markdown("### 📚 知识库文档管理")
    st.markdown("查看 RAG 知识库中的所有文档块及其元数据、向量信息。")

    st.info(f"原始文档 {len(KNOWLEDGE_DOCUMENTS)} 篇 → 语义分块后 {len(chunks)} 个 Chunk")

    # 分块统计
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        st.metric("原始文档数", len(KNOWLEDGE_DOCUMENTS))
    with col_s2:
        st.metric("分块后 Chunk 数", len(chunks))
    with col_s3:
        avg_len = sum(c.metadata["char_count"] for c in chunks) // max(len(chunks), 1)
        st.metric("平均块长度", f"{avg_len} 字")

    st.markdown("---")

    doc_types = ["全部"] + sorted(set(c.doc_type for c in chunks))
    selected_type = st.selectbox("按类型筛选", doc_types)

    filtered = chunks if selected_type == "全部" else [c for c in chunks if c.doc_type == selected_type]

    st.markdown(f"**共 {len(filtered)} 个文档块**")

    for chunk in filtered:
        tag_class = {
            "Industry": "tag-industry", "Company": "tag-company",
            "Risk": "tag-risk", "Valuation": "tag-valuation",
            "Investment": "tag-investment",
        }.get(chunk.doc_type, "tag-default")

        with st.expander(f"Chunk #{chunk.chunk_id} | {chunk.source} | {chunk.doc_type} | {chunk.metadata['char_count']}字"):
            st.markdown(
                f'<span class="tag {tag_class}">{chunk.doc_type}</span>'
                f'<span class="tag tag-default">ID: {chunk.chunk_id}</span>'
                f'<span class="tag tag-default">来源: {chunk.source}</span>'
                f'<span class="tag tag-default">字数: {chunk.metadata["char_count"]}</span>'
                f'<span class="tag tag-default">句数: {chunk.metadata.get("sentence_count", "?")}</span>',
                unsafe_allow_html=True,
            )
            st.markdown("---")
            st.write(chunk.text)

            vec = next(v for c, v in embedded if c.chunk_id == chunk.chunk_id)
            nonzero = np.count_nonzero(vec)
            st.caption(f"向量维度: {len(vec)} | 非零维度: {nonzero} | 模长: {np.linalg.norm(vec):.4f}")


# ----------------------------------------------------------
# Tab 3: 向量检索
# ----------------------------------------------------------
with tab3:
    st.markdown("### 🔍 向量检索实验")
    st.markdown("手动输入查询，观察向量检索的相似度排名和检索效果。")

    search_query = st.text_input(
        "输入检索查询：",
        placeholder="例如：茅台估值",
        key="search_query",
    )

    search_k = st.slider("返回数量", 1, len(chunks), 5, key="search_k")

    if st.button("🔍 检索", key="search_btn") and search_query.strip():
        results = retrieve_top_k(db, search_query, top_k=search_k)

        st.markdown("#### 相似度排名")
        for i, result in enumerate(results, 1):
            sim = result["similarity"]
            col1, col2 = st.columns([1, 4])
            with col1:
                st.markdown(f"**#{i}**")
            with col2:
                st.progress(min(sim, 1.0))
                st.caption(
                    f"相似度: {sim:.2%} | {result['source']} | {result['doc_type']} | "
                    f"{result['text'][:60]}..."
                )

        st.markdown("---")
        st.markdown("#### 详细内容")
        for i, result in enumerate(results, 1):
            with st.expander(f"#{i} 相似度={result['similarity']:.2%} | {result['source']}"):
                st.write(result["text"])
                st.json({
                    "chunk_id": result["id"],
                    "source": result["source"],
                    "type": result["doc_type"],
                    "similarity": f"{result['similarity']:.4f}",
                })


# ----------------------------------------------------------
# Tab 4: 面试题集
# ----------------------------------------------------------
with tab4:
    st.markdown("### 📝 RAG 面试题集")
    st.markdown("覆盖 RAG 全流程 6 大核心知识点的面试考察题，附详细参考答案。")

    topic_names = {
        "chunking": "1. 文档分块 (Chunking)",
        "embedding": "2. 向量化 (Embedding)",
        "vectordb": "3. 向量数据库 (Vector DB)",
        "retrieval": "4. 相似度检索 (Retrieval)",
        "prompt": "5. Prompt 拼接 (Assembly)",
        "generation": "6. LLM 生成 (Generation)",
    }

    topic_icons = {
        "chunking": "✂️",
        "embedding": "🔢",
        "vectordb": "🗄️",
        "retrieval": "🔍",
        "prompt": "📝",
        "generation": "🤖",
    }

    for topic_key, topic_title in topic_names.items():
        questions = INTERVIEW_QUESTIONS[topic_key]
        icon = topic_icons[topic_key]
        st.markdown(f"#### {icon} {topic_title} ({len(questions)} 题)")

        for j, iq in enumerate(questions, 1):
            with st.expander(f"Q{j}: {iq['q']}"):
                st.markdown(f'<div class="interview-box">', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-q">Q: {iq["q"]}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="interview-a">{iq["a"]}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("")


# ----------------------------------------------------------
# Tab 5: RAG 原理
# ----------------------------------------------------------
with tab5:
    st.markdown("### 💡 RAG 原理详解")

    st.markdown("---")
    st.markdown("#### 什么是 RAG？")
    st.markdown("""
    **RAG (Retrieval-Augmented Generation)** = 检索增强生成

    RAG 是一种结合「信息检索」和「大语言模型生成」的技术架构。它先从外部知识库中检索与用户问题相关的文档片段，再将这些片段作为上下文注入 LLM 的 Prompt，让模型基于检索到的事实生成回答。

    **核心思想：** 与其让 LLM 记住所有知识（通过训练），不如在推理时临时查找知识（通过检索）。
    """)

    st.markdown("---")
    st.markdown("#### 为什么要用 RAG？")
    st.markdown("""
    | 问题 | 纯大模型 | RAG |
    |------|---------|-----|
    | 知识时效性 | 训练数据截止后无法更新 | 可随时更新知识库 |
    | 领域专业性 | 通用知识，缺乏深度 | 注入专业知识库 |
    | 事实准确性 | 可能产生幻觉 | 基于检索事实回答 |
    | 数据安全性 | 数据需上传训练 | 知识库可本地部署 |
    | 可溯源 | 无法追溯信息来源 | 回答附带知识来源 |
    | 成本 | 微调训练成本高 | 只需检索+推理，成本低 |
    """)

    st.markdown("---")
    st.markdown("#### RAG 7 步流程详解")

    rag_steps_detail = [
        ("1. 文档分块 (Chunking)", "将知识库文档按语义主题切分为固定大小的文本块。策略包括固定长度分块、句子级分块、语义分块等。每块保留元数据（来源、类型、时间、行业标签）。关键参数：chunk_size（块大小）和 overlap（块间重叠）。"),
        ("2. 向量化 (Embedding)", "使用预训练 Embedding 模型（如 BGE、text-embedding-ada-002），将每个文本块编码为固定维度的稠密向量（如 768/1024/1536 维）。语义相近的文本在向量空间中距离更近。注意：查询和文档必须用同一个模型。"),
        ("3. 存入向量数据库", "将向量及元数据存入向量数据库（如 Chroma、Pinecone、Weaviate、Milvus）。向量数据库使用 ANN（近似最近邻）索引算法（如 HNSW、IVF）支持高效检索，可在百万级向量中实现毫秒级查询。"),
        ("4. 查询向量化 (Query Embedding)", "将用户的自然语言问题用同一个 Embedding 模型编码为查询向量。这一步将用户问题从「文本」转换为「向量」，使其能与知识库中的文档向量在同一空间中比较。"),
        ("5. 相似度检索 Top-K (Retrieval)", "计算查询向量与知识库中所有向量的余弦相似度，按相似度降序排列，返回最相关的 K 个文档块。可结合相似度阈值过滤、Reranker 重排序等优化手段。"),
        ("6. Prompt 拼接 (Assembly)", "将系统指令（角色、规则）+ 检索到的 Top-K 知识片段（标注来源和相似度）+ 用户原始问题，拼接为完整的 Prompt。需控制总长度在模型上下文窗口内。"),
        ("7. LLM 生成 (Generation)", "大语言模型基于增强后的 Prompt 生成回答。通过检索知识约束生成，有效减少幻觉。可加入后处理校验（Verify Agent）确保生成内容与检索结果一致。"),
    ]

    for title, desc in rag_steps_detail:
        st.markdown(f"**{title}**")
        st.markdown(f"&nbsp;&nbsp;&nbsp;{desc}")
        st.markdown("")

    st.markdown("---")
    st.markdown("#### RAG 优化方向")

    st.markdown("""
    | 优化方向 | 方法 | 说明 |
    |---------|------|------|
    | 分块优化 | 语义分块、递归分块 | 提高分块质量，减少语义截断 |
    | 检索优化 | 混合检索 (BM25+向量) | 结合精确匹配和语义匹配 |
    | 排序优化 | Reranker 重排序 | 用 Cross-Encoder 对 Top-K 精排 |
    | 查询优化 | Query 改写/扩展 | 改写用户查询提升检索效果 |
    | 生成优化 | 调整 temperature | 降低温度减少幻觉 |
    | 评估优化 | RAGAS 评估框架 | 自动化评估检索和生成质量 |
    """)

    st.markdown("---")
    st.markdown("#### RAG vs Fine-tuning")

    st.markdown("""
    | 维度 | RAG | Fine-tuning |
    |------|-----|-------------|
    | 目标 | 注入知识 | 调整模型行为/风格 |
    | 知识更新 | 实时更新，无需重训 | 需重新训练 |
    | 成本 | 低（只需检索+推理） | 高（需训练数据和算力） |
    | 可解释性 | 高（可溯源） | 低（黑盒） |
    | 适用场景 | 知识密集型问答 | 风格/格式适配 |
    | 最佳实践 | **两者结合：先微调适配领域，再用 RAG 注入知识** | |

    > **Fin Synagent 就是先用 SFT 微调白酒领域模型，再用 RAG 检索知识库，两者结合实现最佳效果。**
    """)

    st.markdown("---")
    st.markdown("#### 在 Fin Synagent 中的应用")
    st.markdown("""
    在 Fin Synagent Consult 工作流中，每个 Expert Agent 内部使用 RAG 检索专业知识库：

    1. **White Wine Expert (白酒行业专家)** 使用 RAG 检索白酒行业知识库
    2. 检索到的知识片段作为参考材料注入 LLM 的 Prompt
    3. 确保投资建议有据可依，减少幻觉
    4. Critic Agent 会检查生成内容与检索结果是否一致
    5. Verify Agent 做事实校验，防止 AI 幻觉

    **知识库来源包括：** 行业分析报告、公司研报、政策文件、消费趋势报告等。
    """)
