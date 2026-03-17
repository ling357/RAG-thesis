"""
向量数据库模块

核心原理：
1. Embedding（嵌入）：把每段文字转成一个数字向量（如 1024 维）
   - 语义相近的文本，向量距离也近
   - 例如 "机器学习" 和 "深度学习" 的向量很接近
2. FAISS：Facebook 开源的向量检索库
   - 把所有文本块的向量存进去
   - 查询时，把问题也变成向量，找最相似的 k 个文本块
"""

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from document_loader import split_documents
import os


def get_embedding_model(api_key: str) -> OpenAIEmbeddings:
    """
    获取智谱的 Embedding 模型

    智谱的 API 兼容 OpenAI 格式，所以我们用 OpenAI 的类，
    只需要把 base_url 改成智谱的地址即可
    """
    embeddings = OpenAIEmbeddings(
        model="embedding-3",  # 智谱的 embedding 模型
        openai_api_key=api_key,
        openai_api_base="https://open.bigmodel.cn/api/paas/v4",
        chunk_size=64,  # 智谱 API 单次最多 64 条文本
    )
    return embeddings


EMBED_BATCH_SIZE = 32  # 手动分批大小，低于智谱 API 的 64 限制，留安全余量


def _batch_build_faiss(chunks: list, embeddings) -> FAISS:
    """
    手动分批构建 FAISS，避免一次性传入过多文本触发 API 批量限制。
    先用第一批创建 FAISS，后续批次逐步合并。
    """
    if not chunks:
        raise ValueError("没有可用的文本块")

    total = len(chunks)
    print(f"共 {total} 个文本块，分批构建（每批 {EMBED_BATCH_SIZE} 条）...")

    # 第一批：创建 FAISS
    first_batch = chunks[:EMBED_BATCH_SIZE]
    vectorstore = FAISS.from_documents(first_batch, embeddings)
    print(f"  批次 1/{(total - 1) // EMBED_BATCH_SIZE + 1} 完成 ({len(first_batch)} 条)")

    # 后续批次：逐批添加
    for i in range(EMBED_BATCH_SIZE, total, EMBED_BATCH_SIZE):
        batch = chunks[i:i + EMBED_BATCH_SIZE]
        batch_vs = FAISS.from_documents(batch, embeddings)
        vectorstore.merge_from(batch_vs)
        batch_num = i // EMBED_BATCH_SIZE + 1
        total_batches = (total - 1) // EMBED_BATCH_SIZE + 1
        print(f"  批次 {batch_num}/{total_batches} 完成 ({len(batch)} 条)")

    print(f"[OK] 全部 {total} 条文本块已构建完成")
    return vectorstore


def create_vectorstore(chunks: list, api_key: str, save_dir: str = "vectorstore") -> FAISS:
    """
    将文本块转为向量并存入 FAISS

    过程：
    1. 每个 chunk 的文本 → Embedding 模型 → 得到一个向量
    2. 所有向量存入 FAISS 索引
    3. 保存到磁盘，下次直接加载，不用重新计算
    """
    embeddings = get_embedding_model(api_key)

    print("正在生成向量并构建索引，请稍候...")
    vectorstore = _batch_build_faiss(chunks, embeddings)

    # 保存到本地，避免重复计算
    vectorstore.save_local(save_dir)
    print(f"[OK] 向量数据库已保存到 {save_dir}/")
    return vectorstore


def load_vectorstore(api_key: str, save_dir: str = "vectorstore") -> FAISS:
    """加载已保存的向量数据库"""
    if not os.path.exists(save_dir):
        raise FileNotFoundError(
            f"向量数据库 {save_dir} 不存在，请先运行 create_vectorstore 构建"
        )
    embeddings = get_embedding_model(api_key)
    vectorstore = FAISS.load_local(
        save_dir, embeddings, allow_dangerous_deserialization=True
    )
    print(f"[OK] 已加载向量数据库 ({save_dir})")
    return vectorstore


def create_vectorstore_from_files(file_paths: list[str], api_key: str, save_dir: str | None = None) -> FAISS:
    """从 PDF 文件路径列表构建 FAISS 向量库"""
    all_documents = []
    for path in file_paths:
        loader = PyPDFLoader(path)
        all_documents.extend(loader.load())

    chunks = split_documents(all_documents)
    embeddings = get_embedding_model(api_key)

    print(f"正在为 {len(file_paths)} 个文件生成向量...")
    vectorstore = _batch_build_faiss(chunks, embeddings)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        vectorstore.save_local(save_dir)
        print(f"[OK] 向量数据库已保存到 {save_dir}/")

    return vectorstore
