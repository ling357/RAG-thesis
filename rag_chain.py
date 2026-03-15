"""
RAG 链模块 — 整个系统的核心

流程：
用户提问 → 向量检索找到相关段落 → 把段落塞入Prompt → 大模型生成回答

这就是 RAG 的精髓：
- 不靠大模型"记住"所有知识
- 而是每次问答时，临时"翻书"找答案
"""

import time
import threading
from langchain_openai import ChatOpenAI
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import PromptTemplate


# 自定义 Prompt 模板 — 告诉大模型该怎么回答
PROMPT_TEMPLATE = """你是一个专业的AI论文助手。请根据以下检索到的论文内容回答用户的问题。

要求：
1. 只根据提供的参考内容回答，不要编造信息
2. 如果参考内容中没有相关信息，请明确告知用户
3. 回答要准确、专业，并尽量引用原文
4. 用中文回答

参考内容：
{context}

聊天历史：
{chat_history}

用户问题：{question}

回答："""

# 会话超时时间（秒）
SESSION_TIMEOUT = 30 * 60  # 30 分钟


def create_rag_chain(vectorstore, api_key: str):
    """
    创建 RAG 对话链

    组件说明：
    - ChatOpenAI: 调用智谱GLM-4模型进行文本生成
    - ConversationalRetrievalChain: LangChain提供的对话式检索链
      它会自动完成：检索相关文档 → 构建Prompt → 调用LLM → 返回回答
    - Memory: 记住最近5轮对话，支持多轮问答
    """

    # 初始化智谱GLM-4模型
    llm = ChatOpenAI(
        model="glm-4-flash",  # 智谱的GLM-4-Flash模型，速度快且免费
        openai_api_key=api_key,
        openai_api_base="https://open.bigmodel.cn/api/paas/v4",
        temperature=0.1,  # 低温度 = 回答更确定、更保守
    )

    # 对话记忆：记住最近5轮对话
    memory = ConversationBufferWindowMemory(
        k=5,
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    # 构建检索器：每次从向量库中取最相关的 4 个文本块
    retriever = vectorstore.as_retriever(
        search_type="similarity",  # 相似度检索
        search_kwargs={"k": 4},    # 返回 top-4 相关段落
    )

    # 组装 RAG 链
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,  # 返回引用的原文段落
        combine_docs_chain_kwargs={
            "prompt": PromptTemplate(
                template=PROMPT_TEMPLATE,
                input_variables=["context", "chat_history", "question"],
            )
        },
    )

    return qa_chain


def ask(qa_chain, question: str) -> dict:
    """
    提问并获取回答

    返回值包含：
    - answer: 模型的回答
    - source_documents: 引用的原文段落（可以展示出处）
    """
    result = qa_chain.invoke({"question": question})
    return {
        "answer": result["answer"],
        "sources": result.get("source_documents", []),
    }


class SessionManager:
    """按 session_id 管理独立对话链，支持自动清理过期会话"""

    def __init__(self, vectorstore, api_key: str):
        self.default_vectorstore = vectorstore
        self.api_key = api_key
        self._sessions: dict[str, dict] = {}  # {session_id: {"chain": ..., "last_active": ...}}
        self._session_vectorstores: dict = {}  # {session_id: vectorstore}
        self._lock = threading.Lock()

    def get_chain(self, session_id: str):
        """获取或创建指定 session 的对话链"""
        with self._lock:
            now = time.time()
            if session_id in self._sessions:
                self._sessions[session_id]["last_active"] = now
                return self._sessions[session_id]["chain"]
            # 使用 session 专属向量库（如有），否则用默认
            vs = self._session_vectorstores.get(session_id, self.default_vectorstore)
            chain = create_rag_chain(vs, self.api_key)
            self._sessions[session_id] = {"chain": chain, "last_active": now}
            return chain

    def set_session_vectorstore(self, session_id: str, vectorstore):
        """设置某个会话当前使用的向量库，并重建其 chain"""
        with self._lock:
            self._session_vectorstores[session_id] = vectorstore
            # 重建 chain 以使用新的向量库
            now = time.time()
            chain = create_rag_chain(vectorstore, self.api_key)
            self._sessions[session_id] = {"chain": chain, "last_active": now}

    def reset_session_vectorstore(self, session_id: str):
        """重置为默认向量库"""
        with self._lock:
            self._session_vectorstores.pop(session_id, None)
            now = time.time()
            chain = create_rag_chain(self.default_vectorstore, self.api_key)
            self._sessions[session_id] = {"chain": chain, "last_active": now}

    def cleanup_expired(self):
        """清理超过 30 分钟未活跃的会话"""
        with self._lock:
            now = time.time()
            expired = [
                sid for sid, info in self._sessions.items()
                if now - info["last_active"] > SESSION_TIMEOUT
            ]
            for sid in expired:
                del self._sessions[sid]
                self._session_vectorstores.pop(sid, None)
            if expired:
                print(f"[清理] 已移除 {len(expired)} 个过期会话")

    def session_count(self) -> int:
        return len(self._sessions)
