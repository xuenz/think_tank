import json
from typing import Any

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.requests import Request
from pathlib import Path
from fastapi.responses import FileResponse, StreamingResponse
from app.api.schema.query_schema import QueryRequestSchema, AsyncQueryResponseSchema, SyncQueryResponseSchema, \
    ClearHistoryResponseSchema, SearchHistoryResultResponseSchema, SearchHistoryItemResponseSchema
from app.process.query.agent.state import create_query_default_state
from app.shared.runtime.logger import PROJECT_ROOT, logger
from mimetypes import guess_type
from app.shared.utils.sse_utils import sse_generator, create_sse_queue, push_to_session, SSEEvent
from datetime import datetime
from app.process.query.agent.main_graph import query_graph
from app.rag.query.config import ALL_RECALL_FAILED_ANSWER, RECALL_NODE_KEYS
from app.shared.utils.task_utils import get_done_task_list, get_failed_task_list, to_cn_names, update_task_status, \
    TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_DEGRADED, TASK_STATUS_FAILED, clear_task
from app.shared.clients.mongo_history_utils import get_recent_messages,clear_history
app = FastAPI()

# 健康检查接口
@app.get("/health")
def health_status():
    logger.info(f"{datetime.now()}进行服务状态健康检查")
    return {
        "code":0,
    }


# 返回 html 界面接口
@app.get("/html")
def return_html():
    html_path_obj: Path = PROJECT_ROOT /'app'/ 'resources' / 'htmls' / 'chat.html'
    return FileResponse(
        path=html_path_obj,
        media_type=guess_type(html_path_obj.name)[0]
    )



# 流式响应接口
@app.get("/stream/{session_id}")
def stream_response(session_id:str,request:Request):
    logger.info(f"{session_id}建立了流式响应通道")
    return StreamingResponse(
        # request是fastapi将返回的请求包 包装成的对象,1.可以获取各种参数,2.检查连接状态  is_disconnected
        sse_generator(session_id,request),
        media_type='text/event-stream'
    )


def invoke_query_graph(original_query:str,session_id:str,is_stream:bool)-> dict[str,Any]:
    try:
        update_task_status(session_id,TASK_STATUS_PROCESSING,is_stream)
        state = create_query_default_state(
            original_query=original_query,
            session_id=session_id,
            is_stream=is_stream
        )
        logger.info(f"开始调用图流程,传入参数为:\n {json.dumps(state,indent=4,ensure_ascii=False)}")
        result = query_graph.invoke(state)
        recall_errors = result.get("recall_errors") or {}
        failed_keys = [k for k in RECALL_NODE_KEYS if k in recall_errors]
        degraded_sources = to_cn_names(list(recall_errors.keys()))
        failed_list = get_failed_task_list(session_id)
        all_failed = len(failed_keys) == len(RECALL_NODE_KEYS)

        if all_failed:
            error_message = result.get("answer") or ALL_RECALL_FAILED_ANSWER
            logger.error(f"查询全链路召回故障, session_id={session_id}, recall_errors={recall_errors}")
            update_task_status(session_id, TASK_STATUS_FAILED, is_stream)
            if is_stream:
                push_to_session(
                    session_id,
                    SSEEvent.ERROR,
                    {
                        "error": error_message,
                        "status": TASK_STATUS_FAILED,
                        "degraded_sources": degraded_sources,
                        "failed_list": failed_list,
                    }
                )
            return {
                **result,
                "status": TASK_STATUS_FAILED,
                "status_code": 503,
                "error": error_message,
                "degraded": True,
                "degraded_sources": degraded_sources,
                "failed_list": failed_list,
            }

        final_status = TASK_STATUS_DEGRADED if recall_errors else TASK_STATUS_COMPLETED
        if recall_errors:
            logger.warning(f"查询部分降级完成, session_id={session_id}, recall_errors={recall_errors}")
        update_task_status(session_id, final_status, is_stream)
        if is_stream:
            push_to_session(
                session_id,
                SSEEvent.FINAL,
                {
                    "answer": result.get("answer"),
                    "status": final_status,
                    "image_urls": result.get("image_urls") or [],
                    "degraded": bool(recall_errors),
                    "degraded_sources": degraded_sources,
                    "failed_list": failed_list,
                }
            )
        logger.info(f"调用图完成,状态={final_status},结果状态为:\n {json.dumps(result,indent=4,ensure_ascii=False)}")

        return {
            **result,
            "status": final_status,
            "degraded": bool(recall_errors),
            "degraded_sources": degraded_sources,
            "failed_list": failed_list,
        }
    except Exception as e:
        logger.exception(f"查询图执行过程中出现错误:{e}")
        update_task_status(session_id,TASK_STATUS_FAILED,is_stream)
        error_message = f"查询图执行过程中出现错误:{e}"
        if is_stream:
            push_to_session(session_id,SSEEvent.ERROR,{"error": error_message})
        return {"answer": "", "image_urls": [], "error": error_message, "status_code": 500}
    finally:
        if is_stream:
            push_to_session(session_id, SSEEvent.CLOSE, {})



# 查询问题接口
@app.post("/query")
def initial_query(request:QueryRequestSchema,tasks:BackgroundTasks):
    query = request.query
    session_id = request.session_id
    is_stream = request.is_stream

    if is_stream:
        # 每次重新调用的开始时清空task utils中列表中的节点
        clear_task(session_id)
        create_sse_queue(session_id)
        tasks.add_task(invoke_query_graph,query,session_id,is_stream)

        return AsyncQueryResponseSchema(
            message=f"{query}开始查询...",
            session_id=session_id
        )

    result = invoke_query_graph(query,session_id,is_stream)
    if result.get("error"):
        raise HTTPException(status_code=result.get("status_code", 500), detail=result["error"])
    return SyncQueryResponseSchema(
        message=f"{query}问题查询成功!",
        session_id=session_id,
        answer=result.get("answer",""),
        done_list=get_done_task_list(session_id),
        image_urls=result.get("image_urls") or [],
        status=result.get("status", TASK_STATUS_COMPLETED),
        degraded=result.get("degraded", False),
        degraded_sources=result.get("degraded_sources") or [],
        failed_list=result.get("failed_list") or [],
    )
# 查询聊天记录
@app.get("/history/{session_id}")
def search_history(session_id:str,limit:int=10):
    history_messages = get_recent_messages(session_id,limit)
    logger.info(f"查询{session_id}聊天记录为:{history_messages}")
    return SearchHistoryResultResponseSchema(
        session_id=session_id,
        items=[
            SearchHistoryItemResponseSchema(
                id = str(message.get("_id")),
                session_id = session_id,
                role=message.get("role"),
                text=message.get("text"),
                rewritten_query=message.get("rewritten_query") or "",
                item_names=message.get("item_names") or [],
                image_urls=message.get("image_urls") or [],
                ts = message.get("ts")
            ) for message in history_messages
        ]
    )
# 清空聊天记录
@app.delete("/history/{session_id}")
def clear_history_api(session_id: str):
    deleted_count = clear_history(session_id)
    logger.info(f"已经将session_id为:{session_id}的历史记录清空!清空了{deleted_count}条")
    return ClearHistoryResponseSchema(
        message=f"已经将session_id为:{session_id}的历史记录清空!清空了{deleted_count}条",
        deleted_count=deleted_count
    )
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=8001)