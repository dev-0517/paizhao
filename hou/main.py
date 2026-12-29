import os
import re
import base64
import sqlite3
import bcrypt
import jwt
import httpx
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel

BASE = os.path.dirname(__file__)
load_dotenv(os.path.join(BASE, ".env"))
DB = os.path.join(BASE, "data", "app.db")
UPLOADS = os.path.join(BASE, "uploads")
os.makedirs(os.path.dirname(DB), exist_ok=True)
os.makedirs(UPLOADS, exist_ok=True)

SECRET = os.getenv("JWT_SECRET_KEY", "photo-solver-secret-key-change-me-2026")
PORT = int(os.getenv("PORT", "8001"))
now = lambda: datetime.now(timezone.utc).isoformat()

conn = sqlite3.connect(DB, check_same_thread=False)
conn.row_factory = sqlite3.Row
conn.executescript("""
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, thread_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, image_url TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS favorites (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, image_url TEXT, thread_id TEXT, created_at TEXT NOT NULL);
""")
conn.commit()

def model_image(url):
    """本地图片转为 base64，供远端视觉模型读取"""
    if "localhost" not in url and not url.startswith("/uploads/"):
        return url
    path = os.path.join(UPLOADS, url.split("/uploads/", 1)[-1].split("?")[0])
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
            "gif": "image/gif", "webp": "image/webp", "bmp": "image/bmp"}.get(ext, "image/png")
    with open(path, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode()}"

def save_msg(user_id, thread_id, role, content, image_url=None):
    conn.execute("INSERT INTO messages (user_id,thread_id,role,content,image_url,created_at) VALUES (?,?,?,?,?,?)",
                 (user_id, thread_id, role, content, image_url, now()))
    conn.commit()

def get_user(user_id):
    row = conn.execute("SELECT id,username FROM users WHERE id=?", (user_id,)).fetchone()
    return dict(row) if row else None

# ---- JWT ----
def make_token(user_id):
    return jwt.encode({"sub": str(user_id), "exp": datetime.now(timezone.utc) + timedelta(days=7)}, SECRET, algorithm="HS256")

def current_user(authorization: str = Header(default="")):
    try:
        payload = jwt.decode(authorization.removeprefix("Bearer ").strip(), SECRET, algorithms=["HS256"])
        user = get_user(int(payload["sub"]))
        if not user:
            raise ValueError()
        return user
    except Exception:
        raise HTTPException(401, "未登录或登录已过期")

def uid(config: RunnableConfig):
    return config["configurable"]["user_id"]

@tool
def web_search(query: str) -> str:
    """联网搜索解题方法或相关知识点"""
    print(f"[web_search] query={query!r}", flush=True)
    try:
        key = os.getenv("TAVILY_API_KEY")
        if key:
            data = httpx.post("https://api.tavily.com/search",
                              json={"api_key": key, "query": query, "max_results": 5}, timeout=8).json()
            items = [(r.get("title", ""), r.get("url", "")) for r in data.get("results", [])]
        else:
            html = httpx.get("https://html.duckduckgo.com/html/", params={"q": query}, timeout=8,
                             headers={"User-Agent": "Mozilla/5.0"}).text
            items = [(re.sub(r"<[^>]+>", "", t), u)
                     for u, t in re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.S)[:5]]
        print(f"[web_search] hits={len(items)}", flush=True)
        return "\n".join(f"- {t}: {u}" for t, u in items) or "未检索到结果"
    except Exception as e:
        return f"联网搜索失败：{e}"

@tool
def add_favorite(question: str, answer: str, config: RunnableConfig) -> str:
    """把当前题目加入收藏"""
    cur = conn.execute("INSERT INTO favorites (user_id,question,answer,created_at) VALUES (?,?,?,?)",
                       (uid(config), question, answer, now()))
    conn.commit()
    print(f"[add_favorite] user_id={uid(config)}, id={cur.lastrowid}", flush=True)
    return f"已为 {config['configurable']['username']} 收藏本题（ID: {cur.lastrowid}）"

@tool
def list_favorites(config: RunnableConfig) -> str:
    """查看当前用户的收藏列表"""
    rows = conn.execute("SELECT id,question FROM favorites WHERE user_id=? ORDER BY id DESC", (uid(config),)).fetchall()
    return "\n".join(f"{r['id']}. {r['question']}" for r in rows) or "你还没有收藏任何题目"

@tool
def delete_favorite(favorite_id: int, config: RunnableConfig) -> str:
    """删除当前用户的一条收藏"""
    conn.execute("DELETE FROM favorites WHERE id=? AND user_id=?", (favorite_id, uid(config)))
    conn.commit()
    return "已删除该收藏"

@tool
def clear_favorites(config: RunnableConfig) -> str:
    """清空当前用户的收藏列表"""
    conn.execute("DELETE FROM favorites WHERE user_id=?", (uid(config),))
    conn.commit()
    return "已清空收藏列表"

model = init_chat_model(
    model=os.getenv("MODEL_NAME", "qwen3.5-plus"),
    model_provider="openai",
    base_url=os.getenv("QIANWEN_BASE_URL"),
    api_key=os.getenv("QIANWEN_API_KEY"),
)
agent = create_agent(
    model,
    tools=[web_search, add_favorite, list_favorites, delete_favorite, clear_favorites],
    system_prompt="你是拍照识题 Agent。识别题目（含图片题干），调用联网搜索检索解题方法，输出结构化 Markdown 解析（题目识别、解题思路、详细步骤、答案）。用户要求收藏或查看收藏时调用对应工具。",
)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.mount("/uploads", StaticFiles(directory=UPLOADS), name="uploads")

class AuthBody(BaseModel):
    username: str
    password: str

class ChatBody(BaseModel):
    message: str
    image_url: str | None = None
    thread_id: str

@app.post("/api/v1/auth/register", status_code=201)
def register(body: AuthBody):
    if not 3 <= len(body.username) <= 20:
        raise HTTPException(400, "用户名长度需在 3 到 20 位之间")
    if not 6 <= len(body.password) <= 32:
        raise HTTPException(400, "密码长度需在 6 到 32 位之间")
    hashed = bcrypt.hashpw(body.password.encode()[:72], bcrypt.gensalt()).decode()
    try:
        cur = conn.execute("INSERT INTO users (username,password_hash,created_at) VALUES (?,?,?)",
                           (body.username, hashed, now()))
        conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(409, "用户名已存在")
    return {"id": cur.lastrowid, "username": body.username, "created_at": now()}

@app.post("/api/v1/auth/login")
def login(body: AuthBody):
    row = conn.execute("SELECT * FROM users WHERE username=?", (body.username,)).fetchone()
    if not row or not bcrypt.checkpw(body.password.encode()[:72], row["password_hash"].encode()):
        raise HTTPException(401, "用户名或密码错误")
    user = {"id": row["id"], "username": row["username"]}
    return {"access_token": make_token(user["id"]), "token_type": "bearer", "user": user}

@app.get("/api/v1/auth/me")
def me(user=Depends(current_user)):
    return user

@app.get("/api/v1/oss/presign")
def presign(filename: str, user=Depends(current_user)):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "png"
    content_type = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                    "gif": "image/gif", "webp": "image/webp", "bmp": "image/bmp"}.get(ext, "application/octet-stream")
    return {
        "uploadUrl": f"http://localhost:{PORT}/api/v1/oss/upload?filename={quote(filename)}",
        "contentType": content_type,
        "accessUrl": f"http://localhost:{PORT}/uploads/{filename}",
    }

@app.put("/api/v1/oss/upload")
async def upload(request: Request, filename: str):
    path = os.path.abspath(os.path.join(UPLOADS, filename))
    if not path.startswith(os.path.abspath(UPLOADS) + os.sep):
        raise HTTPException(400, "非法文件名")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(await request.body())
    return {"ok": True}

@app.get("/api/v1/chat/messages")
def get_messages(thread_id: str, user=Depends(current_user)):
    rows = conn.execute("SELECT id,role,content,image_url,created_at FROM messages WHERE user_id=? AND thread_id=? ORDER BY id",
                        (user["id"], thread_id)).fetchall()
    return [dict(r) for r in rows]

@app.delete("/api/v1/chat/messages")
def clear_messages(thread_id: str, user=Depends(current_user)):
    conn.execute("DELETE FROM messages WHERE user_id=? AND thread_id=?", (user["id"], thread_id))
    conn.commit()
    return {"ok": True}

@app.post("/api/v1/chat/stream")
async def chat_stream(body: ChatBody, user=Depends(current_user)):
    rows = conn.execute("SELECT role,content,image_url FROM messages WHERE user_id=? AND thread_id=? ORDER BY id DESC LIMIT 20",
                        (user["id"], body.thread_id)).fetchall()
    history = []
    for r in reversed(rows):
        if r["role"] == "assistant":
            history.append(AIMessage(content=r["content"]))
        else:
            c = [{"type": "text", "text": r["content"]}]
            if r["image_url"]:
                c.append({"type": "image_url", "image_url": {"url": model_image(r["image_url"])}})
            history.append(HumanMessage(content=c))
    save_msg(user["id"], body.thread_id, "user", body.message, body.image_url)

    content = [{"type": "text", "text": body.message}]
    if body.image_url:
        content.append({"type": "image_url", "image_url": {"url": model_image(body.image_url)}})
    cfg = {"configurable": {"thread_id": body.thread_id, "user_id": user["id"], "username": user["username"]}}

    async def gen():
        answer = ""
        try:
            async for chunk, _ in agent.astream({"messages": history + [HumanMessage(content=content)]},
                                               config=cfg, stream_mode="messages"):
                if isinstance(chunk, AIMessageChunk) and chunk.content:
                    text = chunk.content if isinstance(chunk.content, str) else "".join(
                        p.get("text", "") for p in chunk.content if isinstance(p, dict))
                    if text:
                        answer += text
                        yield text
        except Exception as e:
            msg = f"信息检索失败，试试看手动输入题目内容？({e})"
            answer += msg
            yield msg
        finally:
            save_msg(user["id"], body.thread_id, "assistant", answer)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=PORT, reload=True)
