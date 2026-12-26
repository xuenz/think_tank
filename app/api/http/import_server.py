import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, BackgroundTasks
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
    print(status,running_list,done_list)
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
    # 1.为本次文件生成一个唯一的id
    # 随机不重复的字符串 -> 时区 / 时间戳 / ip地址 / mac地址
    task_id = str(uuid.uuid4())
    # 转存文件 /output/时间/task_id/filename/
    upload_file:UploadFile = files[0]
    local_dir_obj = PROJECT_ROOT / "output" /datetime.now().strftime("%Y%m%d")/task_id
    local_dir_obj.mkdir(parents=True,exist_ok=True)
    save_file_path_obj = local_dir_obj / upload_file.filename

    # 客户端 -> uvicorn -> > 1MB -> 本地磁盘缓存临时文件 -> 接口 -> read()读取本地文件
    # data = await upload_file.read()
    with open(save_file_path_obj,"wb") as file_buffer:
        shutil.copyfileobj(upload_file.file,file_buffer)

    # 异步调用图的流程
    state = create_custom_state(local_dir=str(local_dir_obj),local_file_path=str(save_file_path_obj),task_id=task_id)
    task.add_task(invoke_import_graph,state)


    return UploadResponseSchema(
        code=200,
        message=f"文件{upload_file.filename}已经开始解析...",
        task_ids=[task_id]
    )

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app=app,host="0.0.0.0",port=8000)