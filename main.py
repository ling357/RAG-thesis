"""
FastAPI 后端入口

启动方式：
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import uuid
import shutil
import asyncio
import tempfile
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from vector_store import load_vectorstore, create_vectorstore_from_files
from rag_chain import SessionManager, ask

# 加载环境变量
load_dotenv()
API_KEY = os.getenv("ZHIPU_API_KEY")

# 全局状态
session_manager: SessionManager | None = None
vectorstore_ready = False
default_vectorstore = None  # 全局默认向量库引用

# ==================== 分组管理数据结构 ====================

UPLOAD_ROOT = os.path.join(tempfile.gettempdir(), "rag_uploads")
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB
MAX_FILES_PER_UPLOAD = 5
DEFAULT_GROUP_ID = "default"
DEFAULT_GROUP_NAME = "默认论文"


class GroupInfo:
    def __init__(self, name: str, group_id: str, is_default: bool = False):
        self.name = name
        self.group_id = group_id
        self.files: list[str] = []          # 文件名列表
        self.file_paths: list[str] = []     # 磁盘路径列表
        self.vectorstore = None             # 构建后的向量库
        self.building = False
        self.built = False
        self.is_default = is_default
        self.error: str | None = None


class UserData:
    def __init__(self, session_id: str):
        self.groups: dict[str, GroupInfo] = {}
        self.active_group_id: str = DEFAULT_GROUP_ID
        self.upload_dir: str = os.path.join(UPLOAD_ROOT, session_id)

    def ensure_upload_dir(self):
        os.makedirs(self.upload_dir, exist_ok=True)


user_data: dict[str, UserData] = {}  # session_id -> UserData


def get_or_create_user(session_id: str) -> UserData:
    """获取或初始化用户数据，自动创建默认分组"""
    if session_id not in user_data:
        ud = UserData(session_id)
        # 创建默认分组
        default_group = GroupInfo(DEFAULT_GROUP_NAME, DEFAULT_GROUP_ID, is_default=True)
        default_group.vectorstore = default_vectorstore
        default_group.built = True if default_vectorstore else False
        # 填充默认论文文件名
        if os.path.exists("docs"):
            default_group.files = [f for f in os.listdir("docs") if f.endswith(".pdf")]
        ud.groups[DEFAULT_GROUP_ID] = default_group
        user_data[session_id] = ud
    return user_data[session_id]


# ==================== 生命周期 ====================

async def cleanup_loop():
    """后台定时清理过期会话（每 5 分钟执行一次）"""
    while True:
        await asyncio.sleep(300)
        if session_manager:
            session_manager.cleanup_expired()
        # 清理过期用户的上传目录
        expired_sessions = []
        for sid, ud in list(user_data.items()):
            # 简单策略：如果 session_manager 里已无此会话，则清理
            if session_manager and session_manager.session_count() > 0:
                pass  # 只在有活跃会话时检查
            # 实际清理由 session_manager.cleanup_expired 触发后同步
        for sid in expired_sessions:
            ud = user_data.pop(sid, None)
            if ud and os.path.exists(ud.upload_dir):
                shutil.rmtree(ud.upload_dir, ignore_errors=True)
                print(f"[清理] 已删除用户 {sid[:8]}... 的上传目录")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动/关闭生命周期"""
    global session_manager, vectorstore_ready, default_vectorstore

    # 启动时加载向量库
    try:
        default_vectorstore = load_vectorstore(API_KEY, "vectorstore")
        session_manager = SessionManager(default_vectorstore, API_KEY)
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
    active_group: str | None = None


class CreateGroupRequest(BaseModel):
    session_id: str
    name: str


class BuildRequest(BaseModel):
    session_id: str
    group_id: str


class SelectGroupRequest(BaseModel):
    session_id: str
    group_id: str


class RenameGroupRequest(BaseModel):
    session_id: str
    name: str


class DeleteFileRequest(BaseModel):
    session_id: str
    group_id: str
    filename: str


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


@app.get("/api/status")
async def status(session_id: str = Query(default=None)):
    """返回系统状态"""
    pdfs = []
    if os.path.exists("docs"):
        pdfs = [f for f in os.listdir("docs") if f.endswith(".pdf")]

    active_group = None
    if session_id:
        ud = get_or_create_user(session_id)
        group = ud.groups.get(ud.active_group_id)
        if group:
            active_group = group.name

    return {
        "vectorstore_ready": vectorstore_ready,
        "active_sessions": session_manager.session_count() if session_manager else 0,
        "loaded_pdfs": pdfs,
        "active_group": active_group,
    }


# ==================== 分组管理 API ====================

@app.get("/api/groups")
async def get_groups(session_id: str = Query(...)):
    """获取用户所有分组"""
    ud = get_or_create_user(session_id)
    groups = []
    for gid, g in ud.groups.items():
        groups.append({
            "id": g.group_id,
            "name": g.name,
            "file_count": len(g.files),
            "files": g.files,
            "built": g.built,
            "building": g.building,
            "is_default": g.is_default,
            "is_active": gid == ud.active_group_id,
            "error": g.error,
        })
    return {"groups": groups, "active_group_id": ud.active_group_id}


@app.post("/api/groups")
async def create_group(req: CreateGroupRequest):
    """创建新分组"""
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "分组名称不能为空")
    if len(name) > 30:
        raise HTTPException(400, "分组名称不能超过30个字符")

    ud = get_or_create_user(req.session_id)

    # 检查重名
    for g in ud.groups.values():
        if g.name == name:
            raise HTTPException(400, f"分组 '{name}' 已存在")

    group_id = str(uuid.uuid4())[:8]
    ud.groups[group_id] = GroupInfo(name, group_id)
    return {"group_id": group_id, "name": name}


@app.delete("/api/groups/{group_id}")
async def delete_group(group_id: str, session_id: str = Query(...)):
    """删除分组"""
    ud = get_or_create_user(session_id)

    if group_id not in ud.groups:
        raise HTTPException(404, "分组不存在")
    if ud.groups[group_id].is_default:
        raise HTTPException(400, "默认分组不可删除")

    # 如果删除的是当前活跃分组，切回默认
    if ud.active_group_id == group_id:
        ud.active_group_id = DEFAULT_GROUP_ID
        if session_manager and default_vectorstore:
            session_manager.reset_session_vectorstore(session_id)

    # 清理该分组的上传文件
    group = ud.groups[group_id]
    for path in group.file_paths:
        if os.path.exists(path):
            os.remove(path)

    del ud.groups[group_id]
    return {"success": True}


@app.put("/api/groups/{group_id}")
async def rename_group(group_id: str, req: RenameGroupRequest):
    """重命名分组"""
    ud = get_or_create_user(req.session_id)

    if group_id not in ud.groups:
        raise HTTPException(404, "分组不存在")
    if ud.groups[group_id].is_default:
        raise HTTPException(400, "默认分组不可重命名")

    name = req.name.strip()
    if not name:
        raise HTTPException(400, "分组名称不能为空")
    if len(name) > 30:
        raise HTTPException(400, "分组名称不能超过30个字符")

    # 检查重名
    for g in ud.groups.values():
        if g.name == name and g.group_id != group_id:
            raise HTTPException(400, f"分组 '{name}' 已存在")

    ud.groups[group_id].name = name
    return {"success": True, "name": name}


@app.post("/api/groups/{group_id}/delete-file")
async def delete_file(group_id: str, req: DeleteFileRequest):
    """从分组中删除单个文件"""
    ud = get_or_create_user(req.session_id)

    if group_id not in ud.groups:
        raise HTTPException(404, "分组不存在")

    group = ud.groups[group_id]
    if group.is_default:
        raise HTTPException(400, "默认分组不可修改")

    if req.filename not in group.files:
        raise HTTPException(404, "文件不存在")

    idx = group.files.index(req.filename)
    group.files.pop(idx)
    file_path = group.file_paths.pop(idx)

    # 删除磁盘文件
    if os.path.exists(file_path):
        os.remove(file_path)

    # 文件变了，标记需要重新构建
    if group.built:
        group.built = False
        group.vectorstore = None
        group.error = None

    return {"success": True, "remaining_files": group.files}


@app.post("/api/upload")
async def upload_files(
    session_id: str = Form(...),
    group_id: str = Form(...),
    files: list[UploadFile] = File(...),
):
    """上传 PDF 到指定分组"""
    ud = get_or_create_user(session_id)

    if group_id not in ud.groups:
        raise HTTPException(404, "分组不存在")
    if ud.groups[group_id].is_default:
        raise HTTPException(400, "默认分组不允许上传文件")
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(400, f"单次最多上传 {MAX_FILES_PER_UPLOAD} 个文件")

    group = ud.groups[group_id]
    ud.ensure_upload_dir()
    group_dir = os.path.join(ud.upload_dir, group_id)
    os.makedirs(group_dir, exist_ok=True)

    uploaded = []
    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"仅支持 PDF 文件: {f.filename}")

        content = await f.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(400, f"文件 {f.filename} 超过 20MB 限制")

        save_path = os.path.join(group_dir, f.filename)
        with open(save_path, "wb") as fp:
            fp.write(content)

        if f.filename not in group.files:
            group.files.append(f.filename)
            group.file_paths.append(save_path)

        uploaded.append(f.filename)

    # 标记需要重新构建
    if group.built:
        group.built = False
        group.error = None

    return {"uploaded_files": uploaded, "group_id": group_id}


@app.post("/api/build")
async def build_vectorstore(req: BuildRequest):
    """为指定分组构建向量库"""
    ud = get_or_create_user(req.session_id)

    if req.group_id not in ud.groups:
        raise HTTPException(404, "分组不存在")

    group = ud.groups[req.group_id]
    if group.is_default:
        raise HTTPException(400, "默认分组使用预构建向量库，无需构建")
    if group.building:
        raise HTTPException(400, "该分组正在构建中，请稍候")
    if not group.file_paths:
        raise HTTPException(400, "该分组没有文件，请先上传 PDF")

    group.building = True
    group.error = None

    # 后台构建
    async def do_build():
        try:
            loop = asyncio.get_event_loop()
            vs = await loop.run_in_executor(
                None,
                create_vectorstore_from_files,
                group.file_paths,
                API_KEY,
                None,
            )
            group.vectorstore = vs
            group.built = True
            group.building = False

            # 自动切换到新构建的分组
            ud.active_group_id = req.group_id
            if session_manager:
                session_manager.set_session_vectorstore(req.session_id, vs)

            print(f"[构建完成] 用户 {req.session_id[:8]}... 分组 '{group.name}' 构建成功")
        except Exception as e:
            group.building = False
            group.error = str(e)
            print(f"[构建失败] 分组 '{group.name}': {e}")

    asyncio.create_task(do_build())
    return {"status": "building"}


@app.post("/api/groups/select")
async def select_group(req: SelectGroupRequest):
    """切换当前活跃分组"""
    ud = get_or_create_user(req.session_id)

    if req.group_id not in ud.groups:
        raise HTTPException(404, "分组不存在")

    group = ud.groups[req.group_id]
    if not group.built:
        raise HTTPException(400, "该分组尚未构建向量库")

    ud.active_group_id = req.group_id

    if session_manager:
        if group.is_default:
            session_manager.reset_session_vectorstore(req.session_id)
        elif group.vectorstore:
            session_manager.set_session_vectorstore(req.session_id, group.vectorstore)

    return {"active_group_id": req.group_id, "group_name": group.name}
