import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from app.api.schema.import_schema import StatusResponseSchema, UploadResponseSchema
from app.shared.runtime.logger import logger,PROJECT_ROOT
from mimetypes import guess_type
from app.shared.utils.task_utils import get_running_task_list, get_done_task_list, get_task_status, update_task_status, \
    TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED
from datetime import datetime
from app.process.import_.agent.state import create_custom_state, ImportGraphState
from app.process.import_.agent.main_graph import import_graph
app = FastAPI()

ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".md"}
MAX_UPLOAD_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
UPLOAD_READ_CHUNK_SIZE = 1024 * 1024           # 1 MB


def _sanitize_upload_filename(filename: str | None) -> str:
    raw = (filename or "").strip()
    # 兼容 Windows 与 POSIX 路径分隔符，防止 ../../ 路径穿越
    basename = Path(raw.replace("\\", "/")).name
    if not basename or basename in {".", ".."}:
        raise HTTPException(status_code=400, detail="文件名非法或为空")
    ext = Path(basename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {ext or '无扩展名'}，仅支持 .pdf 或 .md",
        )
    return basename

# 返回html文件
@app.get("/html")
def return_html():
    html_path_obj:Path = PROJECT_ROOT / 'app' / 'resources' / 'htmls' / 'import.html'
    return FileResponse(
        path=html_path_obj,
        media_type=guess_type(html_path_obj)[0]
    )
# 返回指定task_id的任务
@app.get("/status/{task_id}")
def return_status(task_id:str):
    status = get_task_status(task_id)
    running_list = get_running_task_list(task_id)
    done_list = get_done_task_list(task_id)
    logger.debug(f"task_id={task_id} status={status} running={running_list} done={done_list}")
    return StatusResponseSchema(
        code=200,
        task_id=task_id,
        status=status,
        running_list=running_list,
        done_list=done_list,
    )

def invoke_import_graph(state:ImportGraphState):
    try:
        update_task_status(state.get('task_id'),TASK_STATUS_PROCESSING)
        result: ImportGraphState = import_graph.invoke(input=state)
        update_task_status(state.get('task_id'), TASK_STATUS_COMPLETED)
    except Exception as e:
        update_task_status(state.get('task_id'), TASK_STATUS_FAILED)
        logger.error(e)

# 上传文件以及图的执行
@app.post("/upload")
async def upload_files_and_invoke_graph(files:list[UploadFile],task:BackgroundTasks):
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一个文件")

    # 1.为本次文件生成一个唯一的id
    task_id = str(uuid.uuid4())
    # 转存文件 /output/时间/task_id/filename
    upload_file:UploadFile = files[0]
    safe_filename = _sanitize_upload_filename(upload_file.filename)

    local_dir_obj = (PROJECT_ROOT / "output" / datetime.now().strftime("%Y%m%d") / task_id).resolve()
    local_dir_obj.mkdir(parents=True, exist_ok=True)
    save_file_path_obj = (local_dir_obj / safe_filename).resolve()
    if not save_file_path_obj.is_relative_to(local_dir_obj):
        raise HTTPException(status_code=400, detail="非法的文件保存路径")

    total_bytes = 0
    try:
        with open(save_file_path_obj, "wb") as file_buffer:
            while True:
                chunk = await upload_file.read(UPLOAD_READ_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件大小超过上限({MAX_UPLOAD_FILE_SIZE_BYTES // (1024 * 1024)}MB)",
                    )
                file_buffer.write(chunk)
    except Exception:
        save_file_path_obj.unlink(missing_ok=True)
        if local_dir_obj.exists() and not any(local_dir_obj.iterdir()):
            local_dir_obj.rmdir()
        raise

    # 异步调用图的流程
    state = create_custom_state(local_dir=str(local_dir_obj),local_file_path=str(save_file_path_obj),task_id=task_id)
    task.add_task(invoke_import_graph,state)


    return UploadResponseSchema(
        code=200,
        message=f"文件{safe_filename}已经开始解析...",
        task_ids=[task_id]
    )

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app=app,host="0.0.0.0",port=8000)