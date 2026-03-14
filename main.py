"""
FastAPI 后端入口

启动方式：
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from vector_store import load_vectorstore
from rag_chain import SessionManager, ask

# 加载环境变量
load_dotenv()
API_KEY = os.getenv("ZHIPU_API_KEY")

# 全局状态
session_manager: SessionManager | None = None
vectorstore_ready = False


async def cleanup_loop():
    """后台定时清理过期会话（每 5 分钟执行一次）"""
    while True:
        await asyncio.sleep(300)
        if session_manager:
            session_manager.cleanup_expired()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动/关闭生命周期"""
    global session_manager, vectorstore_ready

    # 启动时加载向量库
    try:
        vectorstore = load_vectorstore(API_KEY, "vectorstore")
        session_manager = SessionManager(vectorstore, API_KEY)
        vectorstore_ready = True
        print("[启动] 向量库加载完成，服务就绪")
    except Exception as e:
        print(f"[警告] 向量库加载失败: {e}")
        vectorstore_ready = False

    # 启动后台清理任务
    cleanup_task = asyncio.create_task(cleanup_loop())

    yield

    # 关闭时取消清理任务
    cleanup_task.cancel()


app = FastAPI(title="RAG 论文问答系统", lifespan=lifespan)

# 托管静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")


# ==================== 请求/响应模型 ====================

class ChatRequest(BaseModel):
    question: str
    session_id: str


class SourceInfo(BaseModel):
    page: int | str
    content: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]


class StatusResponse(BaseModel):
    vectorstore_ready: bool
    active_sessions: int
    loaded_pdfs: list[str]


# ==================== API 接口 ====================

@app.get("/")
async def serve_index():
    """返回聊天页面"""
    return FileResponse("static/index.html")


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """接收问题，返回 RAG 回答 + 引用来源"""
    if not vectorstore_ready or session_manager is None:
        return ChatResponse(
            answer="系统尚未就绪，向量库未加载。请稍后再试。",
            sources=[],
        )

    # 获取该 session 的对话链
    chain = session_manager.get_chain(req.session_id)

    # 在线程池中执行（避免阻塞事件循环）
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, ask, chain, req.question)

    # 格式化引用来源
    sources = []
    for doc in result.get("sources", []):
        sources.append(SourceInfo(
            page=doc.metadata.get("page", "未知"),
            content=doc.page_content[:300],
        ))

    return ChatResponse(answer=result["answer"], sources=sources)


@app.get("/api/status", response_model=StatusResponse)
async def status():
    """返回系统状态"""
    pdfs = []
    if os.path.exists("docs"):
        pdfs = [f for f in os.listdir("docs") if f.endswith(".pdf")]

    return StatusResponse(
        vectorstore_ready=vectorstore_ready,
        active_sessions=session_manager.session_count() if session_manager else 0,
        loaded_pdfs=pdfs,
    )
