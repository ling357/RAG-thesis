"""
文档加载与切块模块

作用：
1. 读取 docs/ 文件夹下的所有 PDF 论文
2. 把长文档切成小段（chunk），每段约 500 字符
   - 为什么要切块？因为大模型输入有长度限制，而且检索时需要定位到具体段落
   - chunk_size=500：每块大约500字符
   - chunk_overlap=50：相邻块有50字符重叠，避免句子被截断导致语义丢失
"""

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os


def load_documents(docs_dir: str = "docs") -> list:
    """加载 docs 目录下所有 PDF 文件，返回 Document 列表"""

    if not os.path.exists(docs_dir):
        raise FileNotFoundError(f"文档目录 {docs_dir} 不存在，请先创建并放入PDF文件")

    pdf_files = [f for f in os.listdir(docs_dir) if f.endswith(".pdf")]
    if not pdf_files:
        raise FileNotFoundError(f"目录 {docs_dir} 中没有找到PDF文件，请先放入论文")

    # DirectoryLoader 会自动遍历目录下所有匹配的文件
    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    documents = loader.load()
    print(f"[OK] 成功加载 {len(pdf_files)} 个PDF文件，共 {len(documents)} 页")
    return documents


def split_documents(documents: list, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """
    将文档切成小块

    RecursiveCharacterTextSplitter 的切分策略：
    优先按 段落(\\n\\n) → 换行(\\n) → 句号(。) → 空格 的顺序切分
    尽量保持语义完整性
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"[OK] 文档已切分为 {len(chunks)} 个文本块")
    return chunks


if __name__ == "__main__":
    # 可以单独运行此文件测试
    docs = load_documents()
    chunks = split_documents(docs)
    # 打印前3个块看看效果
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- 第{i+1}块 (来源: {chunk.metadata['source']}) ---")
        print(chunk.page_content[:200])
