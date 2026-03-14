"""
Streamlit 前端页面

运行方式：
    streamlit run app.py
"""

import streamlit as st
import os
from dotenv import load_dotenv

from document_loader import load_documents, split_documents
from vector_store import create_vectorstore, load_vectorstore
from rag_chain import create_rag_chain, ask

# 加载 .env 文件中的 API Key
load_dotenv()
API_KEY = os.getenv("ZHIPU_API_KEY")

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="RAG 论文问答系统",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG 论文问答系统")
st.caption("基于 RAG 的学术论文智能问答 —— LangChain + 智谱GLM-4 + FAISS")

# ==================== 侧边栏 ====================
with st.sidebar:
    st.header("系统控制面板")

    # --- 显示已有论文 ---
    st.subheader("📄 已加载论文")
    docs_dir = "docs"
    if os.path.exists(docs_dir):
        pdf_files = [f for f in os.listdir(docs_dir) if f.endswith(".pdf")]
        if pdf_files:
            for f in pdf_files:
                st.write(f"- {f}")
        else:
            st.warning("docs/ 目录下没有 PDF 文件")
    else:
        st.error("docs/ 目录不存在")

    st.divider()

    # --- 向量库状态 + 构建按钮 ---
    st.subheader("🗄️ 向量库状态")
    vectorstore_dir = "vectorstore"
    vectorstore_exists = os.path.exists(vectorstore_dir)

    if vectorstore_exists:
        st.success("向量库已构建")
    else:
        st.warning("向量库未构建")

    btn_label = "重建向量库" if vectorstore_exists else "构建向量库"
    if st.button(btn_label, use_container_width=True):
        with st.spinner("正在加载文档并构建向量库，请稍候..."):
            try:
                docs = load_documents(docs_dir)
                chunks = split_documents(docs)
                create_vectorstore(chunks, API_KEY, vectorstore_dir)
                st.success("向量库构建完成！")
                st.rerun()
            except Exception as e:
                st.error(f"构建失败：{e}")

# ==================== 初始化会话状态 ====================
# session_state 在页面多次重跑之间保持数据不丢失

# 聊天记录列表
if "messages" not in st.session_state:
    st.session_state.messages = []

# RAG 对话链（只初始化一次）
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None


def init_qa_chain():
    """加载向量库 → 创建 RAG 链"""
    if not os.path.exists(vectorstore_dir):
        return None
    try:
        vectorstore = load_vectorstore(API_KEY, vectorstore_dir)
        qa_chain = create_rag_chain(vectorstore, API_KEY)
        return qa_chain
    except Exception as e:
        st.error(f"初始化失败：{e}")
        return None


# 向量库存在但链还没初始化 → 自动初始化
if st.session_state.qa_chain is None and os.path.exists(vectorstore_dir):
    st.session_state.qa_chain = init_qa_chain()

# ==================== 聊天界面 ====================

# 显示历史聊天记录
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📖 查看引用来源"):
                for i, source in enumerate(msg["sources"]):
                    st.markdown(f"**来源 {i+1}** (第{source['page']}页)")
                    st.text(source["content"])
                    st.divider()

# 用户输入框
if prompt := st.chat_input("请输入你的问题，例如：这篇论文的主要研究内容是什么？"):

    if st.session_state.qa_chain is None:
        st.warning("请先在侧边栏点击「构建向量库」按钮！")
    else:
        # 显示用户消息
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 调用 RAG 链获取回答
        with st.chat_message("assistant"):
            with st.spinner("正在检索论文并生成回答..."):
                result = ask(st.session_state.qa_chain, prompt)

            st.markdown(result["answer"])

            # 处理引用来源
            sources_info = []
            if result["sources"]:
                with st.expander("📖 查看引用来源"):
                    for i, doc in enumerate(result["sources"]):
                        page = doc.metadata.get("page", "未知")
                        content = doc.page_content[:300]
                        st.markdown(f"**来源 {i+1}** (第{page}页)")
                        st.text(content)
                        st.divider()
                        sources_info.append({"page": page, "content": content})

            # 保存到聊天记录
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": sources_info,
            })
