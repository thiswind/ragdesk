# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: Copyright 2026 胡矿
# -*- coding: utf-8 -*-
"""RagDesk —— 桌面知识库问答应用（RAG，检索增强生成）。

代码按 RAG 六步分节（解析→分块→嵌入→入库→检索→生成），每节前一行注释
标出第几步。只用 requests、numpy、PySide6；不装 Chroma/FAISS/Milvus——
它们做的也是「存向量、算余弦」这件事，只是更快、更大。"""

import math, os, re, sqlite3
from collections import Counter
from datetime import datetime

import numpy as np
import requests
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QPushButton, QScrollArea, QVBoxLayout, QWidget)

# ---------------------------------------------------------------------
# 顶部配置字典：对话型号、嵌入型号、块长、重叠、各路取几块、融合常数，
# 集中写在这里，想调什么都在这里调
# ---------------------------------------------------------------------
CONFIG = {
    # 环境变量取 RAGDESK_ 前缀；同时兼容旧版 AIP_LLM_ 前缀（新名字优先）
    "chat_model": os.environ.get("RAGDESK_MODEL", os.environ.get(
        "AIP_LLM_MODEL", "deepseek-v4-pro")),  # 对话型号
    "embedding_model": "text-embedding-3-large",  # 嵌入型号（平台上的）
    "embedding_dimensions": 1536,                 # 只留前 1536 维，省一半存储
    "base_url": os.environ.get("RAGDESK_BASE_URL", os.environ.get(
        "AIP_LLM_BASE_URL", "")),                 # 接口地址
    "api_key": os.environ.get("RAGDESK_API_KEY", os.environ.get(
        "AIP_LLM_API_KEY", "")),                  # 密钥（也可由 LLMClient 读）
    "chunk_target": 280,    # 目标每块 280 字左右
    "chunk_overlap": 50,    # 切开处重叠 50 字（约 18%）
    "embed_batch_size": 32, # 一次送一批（32 块）
    "top_k_vector": 8,      # 路一：向量检索取前 8 块
    "top_k_bm25": 8,        # 路二：关键词检索取前 8 块
    "top_k_fused": 4,       # 融合后取前 4 块
    "rrf_k": 60,            # RRF 常数：得分 = 1/(60+名次)
    "temperature": 0.2, "max_tokens": 400,
    "db_path": "kb_assistant.sqlite3",
}
# 界面固定色：普通卡片一套、检索卡片一套（不要渐变、不要重阴影）
C_BG, C_CARD, C_CARD_BORDER = "#F2F2F7", "#FFFFFF", "#E5E5EA"
C_TEXT, C_SUB, C_BLUE, C_GREEN = "#1D1D1F", "#6B6B70", "#0A84FF", "#30D158"
C_HIT_BG, C_HIT_BORDER, C_HIT_TEXT = "#E8F2FF", "#BFDCFF", "#0B5FBF"
FONT = "'PingFang SC'"      # 中文用苹方
# 系统提示写死五条规则（约束 11）
SYSTEM_PROMPT = (
    "你是一个严谨的知识库问答助手，必须遵守以下规则：\n"
    "1. 只能使用提供的材料里的内容回答问题，不得用你自己的知识补充。\n"
    "2. 每条结论都要标注对应材料的编号，如 [1]、[2]。\n"
    "3. 如果材料里没有答案，就只回复一句「材料里没有写」，不要做任何解释。\n"
    "4. 不要输出表格，不要出现材料里没有的名词。\n"
    "5. 材料里出现明确的比例、数字、日期时，直接引用原文数字，"
    "不要自己判断「这不算答案」。")

def label_ss(color, size, weight="normal"):
    """集中生成 QLabel 的透明底样式，免得全文重复长字符串。"""
    return ("QLabel { color: %s; font-size: %dpx; font-weight: %s;"
            " font-family: %s; background: transparent; border: none; }"
            % (color, size, weight, FONT))

# ===== 第 1 步 解析：读 .md/.txt，逐行记下是不是标题、是几级标题 =====
HEADING_RE = re.compile(r"^(#{1,6})\s*(.*?)\s*#*\s*$")

def parse_markdown(text):
    """逐行解析，返回 [(kind, 层级, 内容), ...]。"heading" 行内容是标题
    文本、层级是 # 的个数（1~6）；"text" 是正文、"blank" 是空行（分段用），
    层级均为 0。.txt 没有 # 语法，全部按正文处理，同样走得通。"""
    parsed = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            parsed.append(("blank", 0, ""))
            continue
        m = HEADING_RE.match(stripped)
        if m:
            parsed.append(("heading", len(m.group(1)), m.group(2)))
        else:
            parsed.append(("text", 0, stripped))
    return parsed

# ===== 第 2 步 分块：先按一二级标题分节；节内按空行分段；段落在上限内尽量合并；切开处保留重叠 =====
def split_sections(parsed):
    """按一二级标题分节、节内按空行分段。返回 [(小节名, [段落, ...]), ...]。
    没有标题的文档整篇算一节（小节名「全文」）。"""
    sections, cur_name, cur_paras, cur_lines = [], "全文", [], []

    def flush_lines():
        if cur_lines:
            # 先把内容拼成新字符串存进 cur_paras，再清空临时容器——
            # 存的是拼接结果，clear() 影响不到它
            cur_paras.append("\n".join(cur_lines))
            cur_lines.clear()

    for kind, level, content in parsed:
        if kind == "heading" and level <= 2:      # 只有 1/2 级标题才分节
            flush_lines()
            if cur_paras or cur_name != "全文":
                sections.append((cur_name, cur_paras))
            cur_name, cur_paras = content, []
        elif kind == "blank":
            flush_lines()
        else:
            cur_lines.append(content)
    flush_lines()
    sections.append((cur_name, cur_paras))
    return sections

def merge_paragraphs(section_name, paragraphs):
    """段落在长度上限内尽量合并成一块；超长则切开并保留重叠。
    返回 [(heading, text), ...]——每一项都是 (小节名, 正文) 二元组。"""
    target, overlap = CONFIG["chunk_target"], CONFIG["chunk_overlap"]
    roomy = target + 60           # 上限附近留一点余量
    merged = []
    buf_head, buf_parts = section_name, []
    for para in paragraphs:
        if not buf_parts or sum(len(p) for p in buf_parts) + len(para) <= roomy:
            buf_parts.append(para)               # 没到上限：并进当前块
            continue
        # 到上限：收掉当前块（存的是拼接出的新字符串；之后给 buf_parts
        # 重新赋一个新列表，绝不对已存内容原地 clear）
        merged.append((buf_head, "\n".join(buf_parts)))
        # 重叠：上一块末尾若干字带到下一块开头——免得一句话正好被
        # 切在边界、两边都读不全
        tail = "" if overlap <= 0 else "\n".join(buf_parts)[-overlap:]
        buf_head, buf_parts = section_name, ([tail, para] if tail else [para])
    if buf_parts:
        merged.append((buf_head, "\n".join(buf_parts)))
    # 合并阶段也装不下的超长单块，切成带重叠的小块
    final = []
    step = target - overlap
    for head, text in merged:
        if len(text) <= roomy or step <= 0:
            final.append((head, text))
            continue
        start = 0
        while start < len(text):
            final.append((head, text[start:start + target]))
            if start + target >= len(text):
                break
            start += step
    return final

def chunk_document(text):
    """把整篇文档切成块。返回 [(heading, text), ...] 二元组列表。

    自查两件事（按指令写在函数边上）：
    ① return 出来的每一项都是 (小节名, 正文) 二元组，标题不会在函数内部
      弄丢——后面嵌入和检索都要用到它；
    ② 调用处一律写 `for heading, text in ...` 二元组解包，形状一致。"""
    chunks = []
    for name, paragraphs in split_sections(parse_markdown(text)):
        if paragraphs:
            chunks.extend(merge_paragraphs(name, paragraphs))
    return chunks

# ===== 第 3 步 嵌入：调平台嵌入接口，把每块文字变成向量，并归一化 =====
class LLMClient:
    """OpenAI 兼容接口的极薄封装：对话 + 嵌入。

    - 密钥只从环境变量读（优先 RAGDESK_API_KEY，兼容旧版 AIP_LLM_API_KEY），
      不写进代码、注释、界面。
    - 对话和嵌入的每个请求都带 Authorization: Bearer <密钥>。
    - requests.Session 且 trust_env=False：不读系统代理，直连。注意
      trust_env 是 Session 的属性，不是 requests.post() 的参数（那样写
      会直接报 TypeError）。"""

    def __init__(self):
        # 密钥优先 RAGDESK_API_KEY，兼容旧版 AIP_LLM_API_KEY；只从环境变量读，
        # 不写进代码、注释、界面。
        self.api_key = CONFIG.get("api_key") or os.environ.get(
            "RAGDESK_API_KEY", "") or os.environ.get("AIP_LLM_API_KEY", "")
        self.base_url = CONFIG["base_url"].rstrip("/"); self.session = requests.Session()
        self.session.trust_env = False

    @property
    def ready(self):
        return bool(self.api_key and self.base_url)

    def chat(self, messages):
        resp = self.session.post(
            self.base_url + "/chat/completions",
            headers={"Authorization": "Bearer " + self.api_key},
            json={"model": CONFIG["chat_model"], "messages": messages,
                  "temperature": CONFIG["temperature"],
                  "max_tokens": CONFIG["max_tokens"]}, timeout=120)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def embed(self, batch_texts):
        """把一批文本变成向量，返回归一化后的 (N, D) float32 数组。
        归一化之后，两个向量直接点乘就等于余弦相似度。"""
        resp = self.session.post(
            self.base_url + "/embeddings",
            headers={"Authorization": "Bearer " + self.api_key},
            json={"model": CONFIG["embedding_model"],
                  "dimensions": CONFIG["embedding_dimensions"],
                  "input": [str(t) for t in batch_texts]}, timeout=120)
        resp.raise_for_status()
        vectors = np.array([d["embedding"] for d in resp.json()["data"]],
                           dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

# ===== 第 4 步 入库：SQLite 两张表 chunks / docs，向量按 float32 存 BLOB =====
def init_db(db_path):
    """建两张表。程序一启动就执行本函数，且必须先于任何读库操作——
    否则第一次启动（库文件还不存在）时读库会报「表不存在」而崩溃。"""
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY"
                 " AUTOINCREMENT, doc TEXT, chunk_no INTEGER, heading TEXT,"
                 " text TEXT, vector BLOB)")
    conn.execute("CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY"
                 " AUTOINCREMENT, filename TEXT, chunks INTEGER, chars INTEGER,"
                 " indexed_at TEXT)")
    conn.commit()
    conn.close()

class KBStore:
    """SQLite 存取薄封装。线程约定：每次操作新开连接、用完即关
    （SQLite 连接默认不允许跨线程复用，这样写最稳）。"""

    def __init__(self, db_path=CONFIG["db_path"]):
        self.db_path = db_path
        init_db(db_path)           # 启动即建表：先于一切读库操作

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def load_all(self):
        """读全库。返回 (块列表, 向量矩阵)：块列表每项是
        (doc, chunk_no, heading, text)；矩阵 (N, D) float32 已归一化。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT doc, chunk_no, heading, text, vector FROM chunks"
                " ORDER BY doc, chunk_no").fetchall()
        finally:
            conn.close()
        chunks, vecs = [], []
        for doc, chunk_no, heading, text, blob in rows:
            chunks.append((doc, chunk_no, heading, text))
            vecs.append(np.frombuffer(blob, dtype=np.float32).copy())
        if vecs:
            return chunks, np.vstack(vecs)
        return chunks, np.zeros((0, CONFIG["embedding_dimensions"]),
                                dtype=np.float32)

    def insert_document(self, filename, chunks, vectors):
        """写入一个文档的块。chunks 是 [(heading, text), ...] 二元组，
        vectors 是对应 (N, D) 归一化矩阵。同名旧文档会被替换。"""
        conn = self._connect()
        try:
            conn.execute("DELETE FROM chunks WHERE doc = ?", (filename,))
            conn.execute("DELETE FROM docs WHERE filename = ?", (filename,))
            for i, (heading, text) in enumerate(chunks):
                conn.execute("INSERT INTO chunks (doc, chunk_no, heading,"
                             " text, vector) VALUES (?, ?, ?, ?, ?)",
                             (filename, i + 1, heading, text,
                              np.asarray(vectors[i], dtype=np.float32).tobytes()))
            conn.execute("INSERT INTO docs (filename, chunks, chars,"
                         " indexed_at) VALUES (?, ?, ?, ?)",
                         (filename, len(chunks),
                          sum(len(t) for _h, t in chunks),
                          datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            conn.commit()
        finally:
            conn.close()

    def clear_all(self):
        """清空索引（「重建索引」按钮用）。"""
        conn = self._connect()
        try:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM docs")
            conn.commit()
        finally:
            conn.close()

# ===== 第 5 步 检索：向量检索（余弦）+ 关键词检索（BM25），RRF 融合 =====
def tokenize(text):
    """中文按「相邻两个字」切，英文和数字按词切。不用任何分词库。"""
    tokens = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)]
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(seg) == 1:
            tokens.append(seg)
        for i in range(len(seg) - 1):
            tokens.append(seg[i:i + 2])
    return tokens

def bm25_scores(query_tokens, doc_tokens_list, k1=1.2, b=0.75):
    """算 BM25。doc_tokens_list 是每块分好词的 token 列表（含标题词）。"""
    n = len(doc_tokens_list)
    if n == 0:
        return []
    doc_len = [len(t) for t in doc_tokens_list]
    avg_len = sum(doc_len) / n
    df = Counter()
    for toks in doc_tokens_list:
        df.update(set(toks))
    scores = []
    for i in range(n):
        tf = Counter(doc_tokens_list[i])
        s = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            s += idf * (tf[q] * (k1 + 1)) / (
                tf[q] + k1 * (1 - b + b * doc_len[i] / avg_len))
        scores.append(s)
    return scores

def vector_search(query_vec, matrix, top_k=CONFIG["top_k_vector"]):
    """路一：向量检索。返回 [(块索引, 余弦相似度), ...] 按相似度降序。
    matrix 每行和 query_vec 都已归一化，点乘即余弦相似度（0~1）。"""
    if matrix is None or matrix.shape[0] == 0:
        return []
    sims = matrix @ np.asarray(query_vec, dtype=np.float32).ravel()
    order = np.argsort(-sims)[:top_k]
    return [(int(i), float(sims[i])) for i in order]

def keyword_search(query_tokens, doc_tokens_list, top_k=CONFIG["top_k_bm25"]):
    """路二：关键词检索。返回 [(块索引, BM25 得分), ...] 按得分降序。"""
    if not doc_tokens_list:
        return []
    scores = bm25_scores(query_tokens, doc_tokens_list)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
    return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

def rrf_fuse(rank_lists, k=CONFIG["rrf_k"], top_k=CONFIG["top_k_fused"]):
    """RRF 融合：得分 = 1/(k+名次)，两路相加，取前 top_k。返回
    [(块索引, 融合得分), ...]——每一对第一个是块的索引（整数）、第二个
    才是融合得分（小数）。后面按块索引取块，别把得分当索引用。"""
    combined = {}
    for rank_list in rank_lists:
        for rank, pair in enumerate(rank_list, start=1):
            idx = int(pair[0])            # 只认第一个整数：块索引
            combined[idx] = combined.get(idx, 0.0) + 1.0 / (k + rank)
    ranked = sorted(combined.items(), key=lambda item: -item[1])
    return [(int(i), float(s)) for i, s in ranked[:top_k]]

# ===== 第 6 步 生成：把检索到的块编上号 [1][2][3][4]，连同问题交给模型 =====
def build_context(fused, chunks, sim_by_idx, rank_info):
    """把融合命中的块编成 [1][2][3][4] 材料文本 + 检索卡片数据。fused 是
    [(块索引(整数), 融合得分(小数)), ...]——取块只用第一个整数；融合
    得分不进展示（卡片上的「相似度」是余弦相似度）。"""
    materials, card_rows = [], []
    for display_no, (idx, _fused_score) in enumerate(fused, start=1):
        if not isinstance(idx, int) or not (0 <= idx < len(chunks)):
            continue
        doc, chunk_no, heading, text = chunks[idx]
        materials.append("[%d] %s\n%s" % (display_no, heading, text))
        card_rows.append({       # 「相似度」＝余弦相似度（0~1），非融合得分
            "no": display_no, "doc": doc, "chunk_no": chunk_no,
            "heading": heading, "cos": float(sim_by_idx.get(idx, 0.0)),
            "v_rank": rank_info["vector"].get(idx),
            "b_rank": rank_info["bm25"].get(idx), "chunk_index": idx})
    return "\n\n".join(materials), card_rows

def build_messages(context, question):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": "材料如下：\n\n%s\n\n问题：%s" % (context, question)}]

def human_error(exc, where):
    """把异常翻成一句人话，绝不把英文堆栈甩给用户。"""
    text, low = str(exc), str(exc).lower()
    for keys, msg in (
        (("401", "unauthorized"), "密钥没有生效，请检查环境变量 RAGDESK_API_KEY。"),
        (("404",), "接口地址可能不对，请检查环境变量 RAGDESK_BASE_URL。"),
        (("400", "invalid", "not found"), "型号或参数可能不对，请检查型号设置。"),
        (("connection", "timed out", "timeout"), "网络连不上接口，请稍后再试。"),
    ):
        if any(k in text or k in low for k in keys):
            return msg
    first = text.splitlines()[0][:80] if text else "未知错误"
    return "%s失败了：%s" % (where, first)

# ===== 界面：顶栏 / 左栏（知识库卡片）/ 右栏（对话）/ 底部输入框 =====
class IndexWorker(QObject):
    """后台建索引：解析→分块→嵌入→入库。跨线程发结果一律用
    Signal(object)。不要用 Signal(dict) 或 Signal(list)——PySide6 的
    Signal(dict) 跨线程会把数据丢掉，界面就收不到（比如左栏该点亮的
    块点不亮）。"""
    progress = Signal(object)     # {"filename":…, "done":…, "total":…}
    finished_ok = Signal(object)  # {"filename":…, "chunks":…}
    failed = Signal(object)       # {"message": 一句人话}

    def __init__(self, file_path, db_path, client):
        super().__init__()
        self.file_path, self.db_path, self.client = file_path, db_path, client

    def run(self):
        try:
            filename = os.path.basename(self.file_path)
            with open(self.file_path, "r", encoding="utf-8",
                      errors="replace") as f:
                raw = f.read()
            chunks = chunk_document(raw)
            if not chunks:
                self.failed.emit({"message": "「%s」里没读到可用内容。" % filename})
                return
            total = len(chunks)
            # 标题在前、正文在后拼成嵌入文本——标题里的关键词（比如
            # 「考核方式」）也必须能被检索到，不能只嵌正文丢掉标题
            embed_texts = [(h + "\n" + t if h else t) for h, t in chunks]
            batch = CONFIG["embed_batch_size"]
            parts = []
            for start in range(0, total, batch):     # 一次送一批（32 块）
                parts.append(self.client.embed(embed_texts[start:start + batch]))
                self.progress.emit({"filename": filename, "total": total,
                                    "done": min(start + batch, total)})
            # 后台线程里自己开连接写库（用完即关，不跨线程复用连接）
            KBStore(self.db_path).insert_document(filename, chunks,
                                                  np.vstack(parts))
            self.finished_ok.emit({"filename": filename, "chunks": total})
        except Exception as exc:
            self.failed.emit({"message": human_error(exc, "建索引")})

class QueryWorker(QObject):
    """后台提问：先嵌入问题→两路检索→RRF 融合→交给模型生成。"""
    retrieval_done = Signal(object)  # {"rows":…, "chunk_indexes":…}
    answer_done = Signal(object)     # {"answer":…}
    failed = Signal(object)          # {"message":…}

    def __init__(self, question, snapshot, client):
        super().__init__()
        self.question, self.snapshot, self.client = question, snapshot, client

    def run(self):
        try:
            chunks = self.snapshot["chunks"]
            if not chunks:
                self.failed.emit({"message": "知识库里还没有内容，先上传一份文档。"})
                return
            q_vec = self.client.embed([self.question])[0]   # 问题也归一化
            v_hits = vector_search(q_vec, self.snapshot["matrix"])
            b_hits = keyword_search(tokenize(self.question),
                                    self.snapshot["doc_tokens"])
            fused = rrf_fuse([v_hits, b_hits])
            if not fused:
                self.failed.emit({"message": "检索没有命中任何内容，换个问法试试。"})
                return
            sim_by_idx = {i: s for i, s in v_hits}   # 余弦相似度，按块索引存
            rank_info = {
                "vector": {i: r for r, (i, _s) in enumerate(v_hits, start=1)},
                "bm25": {i: r for r, (i, _s) in enumerate(b_hits, start=1)}}
            context, card_rows = build_context(fused, chunks, sim_by_idx,
                                               rank_info)
            self.retrieval_done.emit({
                "rows": card_rows,
                "chunk_indexes": [row["chunk_index"] for row in card_rows]})
            answer = self.client.chat(build_messages(context, self.question))
            self.answer_done.emit({"answer": answer})
        except Exception as exc:
            self.failed.emit({"message": human_error(exc, "提问")})

class RetrievalCard(QFrame):
    """右栏浅蓝「先查」卡片：检索到了什么、凭什么排名，摆给用户看。这是
    本例子的核心。卡片上的「相似度」是余弦相似度（向量点乘、0~1 的小
    数），不是 RRF 融合得分（那是 0.01 量级的另一个数）。"""

    def __init__(self, rows, parent=None):
        super().__init__(parent)
        self.setStyleSheet("QFrame { background: %s; border: 1px solid %s;"
                           " border-radius: 14px; }" % (C_HIT_BG, C_HIT_BORDER))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12); outer.setSpacing(6)
        head = QLabel("先查　向量检索取前 %d、关键词检索取前 %d，用 RRF 融合后取前 %d"
                      % (CONFIG["top_k_vector"], CONFIG["top_k_bm25"],
                         CONFIG["top_k_fused"]))
        head.setWordWrap(True); head.setStyleSheet(label_ss(C_HIT_TEXT, 15, "600"))
        outer.addWidget(head)
        for row in rows:
            v = "向量第 %d" % row["v_rank"] if row["v_rank"] is not None else "向量未命中"
            b = "关键词第 %d" % row["b_rank"] if row["b_rank"] is not None else "关键词未命中"
            line = QLabel("[%d] %s 第 %d 块　相似度 %.2f　%s　%s"
                          % (row["no"], row["doc"], row["chunk_no"],
                             row["cos"], v, b))
            line.setWordWrap(True); line.setStyleSheet(label_ss(C_HIT_TEXT, 15))
            outer.addWidget(line)

class LeftChunkCard(QFrame):
    """左栏一张小块卡：第 N 块 · 小节名 + 开头四十来个字。命中时「点亮」：
    浅蓝底 #E8F2FF、左边一道 3px 蓝边、标题变成「第 N 块　相似度 0.63」。
    点亮的相似度同样是余弦相似度。"""

    def __init__(self, chunk_no, heading, text, parent=None):
        super().__init__(parent); self.chunk_no, self.heading = chunk_no, heading or "（无标题）"
        self.setObjectName("leftchunk")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10); layout.setSpacing(4)
        self.title_label = QLabel(); self.title_label.setWordWrap(True)
        flat = (text or "").replace("\n", " ")
        self.body_label = QLabel(flat[:40] + ("…" if len(flat) > 40 else ""))
        self.body_label.setWordWrap(True)
        layout.addWidget(self.title_label); layout.addWidget(self.body_label)
        self.set_hit(None)

    def set_hit(self, cos):
        """点亮（cos=余弦相似度；None 熄灭）。"""
        if cos is None:
            self.setStyleSheet("QFrame#leftchunk { background: %s;"
                               " border: 1px solid %s; border-radius: 10px; }"
                               % (C_CARD, C_CARD_BORDER))
            self.title_label.setText("第 %d 块 · %s" % (self.chunk_no, self.heading))
            self.title_label.setStyleSheet(label_ss(C_TEXT, 15, "600"))
            self.body_label.setStyleSheet(label_ss(C_SUB, 14))
        else:
            self.setStyleSheet("QFrame#leftchunk { background: %s;"
                               " border-left: 3px solid %s; border-top: 1px solid %s;"
                               " border-right: 1px solid %s; border-bottom: 1px solid %s;"
                               " border-radius: 10px; }"
                               % (C_HIT_BG, C_BLUE, C_HIT_BORDER,
                                  C_HIT_BORDER, C_HIT_BORDER))
            self.title_label.setText("第 %d 块　相似度 %.2f" % (self.chunk_no, cos))
            self.title_label.setStyleSheet(label_ss(C_HIT_TEXT, 15, "600"))
            self.body_label.setStyleSheet(label_ss("#3A6FA8", 14))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("RagDesk")
        self.resize(1180, 800); self.client = LLMClient()
        # 先建表、再读库——顺序不能反（约束 4）
        self.store = KBStore(CONFIG["db_path"]); self._snapshot = self._make_snapshot()
        self._threads = []    # 持有后台线程引用，防止被提前回收
        self._build_ui(); self._refresh_left()
        self._refresh_top()
        if not self.client.ready:
            self._append_system("还没配置接口地址或密钥：请设置环境变量"
                                " RAGDESK_API_KEY 和 RAGDESK_BASE_URL。")

    # ---------- 数据 ----------
    def _make_snapshot(self):
        """读全库做一份只读快照。嵌入与 BM25 都用「标题在前、正文在后」
        的拼合文本——标题里的关键词才检索得到（验证 13 之 ④）。"""
        chunks, matrix = self.store.load_all()
        embed_texts = [(h + "\n" + t if h else t) for _d, _n, h, t in chunks]
        return {"chunks": chunks, "matrix": matrix,
                "doc_tokens": [tokenize(t) for t in embed_texts]}

    def chunk_count(self):
        return len(self._snapshot["chunks"])

    # ---------- 界面 ----------
    def _build_ui(self):
        central = QWidget()
        central.setAttribute(Qt.WA_StyledBackground, True)
        central.setStyleSheet("background: %s;" % C_BG)   # 窗口底色 #F2F2F7
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 12, 16, 12); root.setSpacing(12)

        def card(fixed_w=None):
            f = QFrame()
            f.setStyleSheet("QFrame { background: %s; border: 1px solid %s;"
                            " border-radius: 14px; }" % (C_CARD, C_CARD_BORDER))
            if fixed_w:
                f.setFixedWidth(fixed_w)
            return f

        def scroll_for(host):
            s = QScrollArea()
            s.setWidgetResizable(True); s.setWidget(host)
            s.setStyleSheet("QScrollArea { background: transparent; border: none; }")
            return s

        # 顶栏：应用名 + 型号小标签 | 绿字状态 | 上传 / 重建索引
        top = card()
        top_h = QHBoxLayout(top)
        top_h.setContentsMargins(16, 12, 16, 12)
        title = QLabel("RagDesk")
        title.setStyleSheet(label_ss(C_TEXT, 26, "700"))
        model_tag = QLabel(CONFIG["chat_model"])
        model_tag.setStyleSheet(
            "QLabel { color: %s; font-size: 13px; font-family: %s;"
            " background: %s; border: 1px solid %s; border-radius: 8px;"
            " padding: 2px 8px; }" % (C_SUB, FONT, C_CARD, C_CARD_BORDER))
        top_h.addWidget(title); top_h.addSpacing(8); top_h.addWidget(model_tag)
        top_h.addStretch(1); self.status_label = QLabel("● 已索引 0 块")
        self.status_label.setStyleSheet(label_ss(C_GREEN, 15))
        top_h.addWidget(self.status_label); top_h.addSpacing(12)
        self.upload_btn = QPushButton("上传文档…"); self.upload_btn.clicked.connect(self.on_upload)
        self._style_outline(self.upload_btn)
        top_h.addWidget(self.upload_btn); self.rebuild_btn = QPushButton("重建索引")
        self.rebuild_btn.clicked.connect(self.on_rebuild); self._style_outline(self.rebuild_btn)
        top_h.addWidget(self.rebuild_btn)
        root.addWidget(top)

        # 中部：左栏（固定 430px 白卡）+ 右栏（对话）
        middle = QHBoxLayout()
        middle.setSpacing(12)
        left_card = card(430)
        left_v = QVBoxLayout(left_card)
        left_v.setContentsMargins(14, 14, 14, 14); left_v.setSpacing(8)
        self.left_title = QLabel(); self.left_title.setStyleSheet(label_ss(C_TEXT, 20, "700"))
        left_v.addWidget(self.left_title)
        hint = QLabel("上传文档后，检索命中的块会在这里点亮。")
        hint.setStyleSheet(label_ss(C_SUB, 13))
        left_v.addWidget(hint)
        left_host = QWidget(); self.left_list_v = QVBoxLayout(left_host)
        self.left_list_v.setContentsMargins(0, 8, 0, 0); self.left_list_v.setSpacing(8)
        left_v.addWidget(scroll_for(left_host), 1)
        middle.addWidget(left_card)

        right_card = card()
        right_v = QVBoxLayout(right_card)
        right_v.setContentsMargins(14, 14, 14, 14); right_v.setSpacing(8)
        self.chat_host = QWidget(); self.chat_v = QVBoxLayout(self.chat_host)
        self.chat_v.setContentsMargins(0, 0, 0, 0); self.chat_v.setSpacing(10)
        self.chat_v.addStretch(1); self.chat_scroll = scroll_for(self.chat_host)
        right_v.addWidget(self.chat_scroll, 1)

        # 底部：输入框（回车即发送）+ 蓝色「发送」按钮
        bottom = QHBoxLayout()
        bottom.setSpacing(8); self.input = QLineEdit()
        self.input.setPlaceholderText("输入问题，回车发送"); self.input.returnPressed.connect(self.on_send)
        self.input.setStyleSheet(
            "QLineEdit { background: %s; border: 1px solid %s; border-radius: 12px;"
            " padding: 10px 14px; font-size: 17px; color: %s; font-family: %s; }"
            "QLineEdit:focus { border: 1px solid %s; }"
            % (C_CARD, C_CARD_BORDER, C_TEXT, FONT, C_BLUE))
        bottom.addWidget(self.input, 1); self.send_btn = QPushButton("发送")
        self.send_btn.clicked.connect(self.on_send); self.send_btn.setStyleSheet(
            "QPushButton { background: %s; color: white; border: none;"
            " border-radius: 12px; padding: 10px 18px; font-size: 17px;"
            " font-family: %s; } QPushButton:disabled { background: #A8CFFA; }"
            % (C_BLUE, FONT))
        bottom.addWidget(self.send_btn)
        right_v.addLayout(bottom)
        middle.addWidget(right_card, 1)
        root.addLayout(middle, 1)

    @staticmethod
    def _style_outline(btn):
        btn.setStyleSheet(
            "QPushButton { background: %s; color: %s; border: 1px solid %s;"
            " border-radius: 12px; padding: 8px 14px; font-size: 15px;"
            " font-family: %s; } QPushButton:disabled { color: #A8CFFA;"
            " border-color: %s; }" % (C_CARD, C_BLUE, C_HIT_BORDER, FONT,
                                      C_CARD_BORDER))

    # ---------- 左栏 ----------
    def _refresh_left(self):
        while self.left_list_v.count():
            item = self.left_list_v.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.left_title.setText("知识库 · %d 块" % self.chunk_count())
        for _doc, chunk_no, heading, text in self._snapshot["chunks"]:
            self.left_list_v.addWidget(LeftChunkCard(chunk_no, heading, text))
        self.left_list_v.addStretch(1)

    def _refresh_top(self):
        self.status_label.setText("● 已索引 %d 块" % self.chunk_count())

    def _highlight(self, chunk_indexes, cos_by_idx):
        """点亮命中块（显示的相似度=余弦相似度，不是融合得分）。"""
        cards = [self.left_list_v.itemAt(i).widget()
                 for i in range(self.left_list_v.count())]
        for w in cards:
            if isinstance(w, LeftChunkCard):
                w.set_hit(None)
        hit = set(int(i) for i in chunk_indexes)
        # 左栏第 i 张卡 = 全库块索引 i（_refresh_left 按同序生成）
        for i, w in enumerate(cards):
            if isinstance(w, LeftChunkCard) and i in hit:
                w.set_hit(float(cos_by_idx.get(i, 0.0)))

    # ---------- 对话区 ----------
    def _append(self, widget):
        self.chat_v.insertWidget(self.chat_v.count() - 1, widget)

    def _bubble(self, text, is_user):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        if is_user:
            label.setStyleSheet(
                "QLabel { background: %s; color: white; border-radius: 14px;"
                " padding: 10px 14px; font-size: 17px; font-family: %s; }"
                % (C_BLUE, FONT))
            h = QHBoxLayout(); h.addStretch(2); h.addWidget(label, 1)
        else:
            label.setStyleSheet(
                "QLabel { background: %s; color: %s; border: 1px solid %s;"
                " border-radius: 14px; padding: 10px 14px; font-size: 17px;"
                " font-family: %s; }" % (C_CARD, C_TEXT, C_CARD_BORDER, FONT))
            h = QHBoxLayout(); h.addWidget(label, 1); h.addStretch(2)
        host = QWidget(); host.setLayout(h); self._append(host)
        self._scroll_bottom()

    def _append_system(self, text):
        self._bubble(text, is_user=False)

    def _scroll_bottom(self):
        sb = self.chat_scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ---------- 后台线程 ----------
    def _launch(self, worker, wiring):
        """统一启动后台线程：wiring 是 [(信号, 槽, 是否收尾), ...]。"""
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        for sig, slot, quit_after in wiring:
            sig.connect(slot)
            if quit_after:
                sig.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater); self._threads.append(thread)
        thread.start()

    # ---------- 事件：上传 / 重建 / 发送 ----------
    def on_upload(self):
        if not self.client.ready:
            self._append_system("还没配置接口地址或密钥：请设置环境变量"
                                " RAGDESK_API_KEY 和 RAGDESK_BASE_URL。")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "选择文档", "", "Markdown / 文本 (*.md *.txt)")
        if not path:
            return
        self._start_index(path)

    def on_rebuild(self):
        """重建索引：清空后提示重新上传（分块、嵌入从头再来一遍）。"""
        self.store.clear_all(); self._snapshot = self._make_snapshot()
        self._refresh_left(); self._refresh_top()
        self._append_system("已清空索引，重新上传文档即可重建。")

    def _start_index(self, path):
        self.upload_btn.setEnabled(False)     # 建索引时按钮变灰
        self.rebuild_btn.setEnabled(False); self.status_label.setText("正在建索引…")
        worker = IndexWorker(path, CONFIG["db_path"], self.client); self._launch(worker, [
            (worker.progress, self._on_index_progress, False),
            (worker.finished_ok, self._on_index_finished, True),
            (worker.failed, self._on_index_failed, True)])

    def _on_index_progress(self, payload):
        # 顶栏进度：「文件名：已完成/总块数」
        self.status_label.setText("%s：%d/%d" % (
            payload.get("filename", ""), payload.get("done", 0),
            payload.get("total", 0)))

    def _on_index_finished(self, payload):
        self._snapshot = self._make_snapshot(); self._refresh_left()
        self._refresh_top(); self.upload_btn.setEnabled(True)
        self.rebuild_btn.setEnabled(True); self._append_system("已索引「%s」，切成 %d 块，向量已入库。"
                            % (payload.get("filename", ""),
                               payload.get("chunks", 0)))

    def _on_index_failed(self, payload):
        self.upload_btn.setEnabled(True)      # 失败后按钮恢复可点
        self.rebuild_btn.setEnabled(True); self._refresh_top()
        self._append_system(payload.get("message", "建索引失败，请重试。"))

    def on_send(self):
        question = self.input.text().strip()
        if not question:
            return
        if not self.client.ready:
            self._append_system("还没配置接口地址或密钥：请设置环境变量"
                                " RAGDESK_API_KEY 和 RAGDESK_BASE_URL。")
            return
        if self.chunk_count() == 0:
            self._append_system("知识库里还没有内容，先上传一份文档。")
            return
        self._bubble(question, is_user=True); self.input.clear()
        self.input.setEnabled(False); self.send_btn.setEnabled(False)
        worker = QueryWorker(question, self._snapshot, self.client); self._launch(worker, [
            (worker.retrieval_done, self._on_retrieval, False),
            (worker.answer_done, self._on_answer, True),
            (worker.failed, self._on_query_failed, True)])

    def _on_retrieval(self, payload):
        rows = payload.get("rows", [])
        cos_by_idx = {row["chunk_index"]: row["cos"] for row in rows}
        self._highlight(payload.get("chunk_indexes", []), cos_by_idx)
        self._append(RetrievalCard(rows)); self._scroll_bottom()

    def _on_answer(self, payload):
        self._append_system(payload.get("answer", "")); self.input.setEnabled(True)
        self.send_btn.setEnabled(True)

    def _on_query_failed(self, payload):
        self.input.setEnabled(True); self.send_btn.setEnabled(True)
        self._append_system(payload.get("message", "出错了，请重试。"))

def main():
    app = QApplication([])
    win = MainWindow()
    win.show()
    app.exec()

if __name__ == "__main__":
    main()
