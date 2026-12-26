import sys

from app.process.query.agent.state import QueryGraphState
from app.shared.runtime.logger import node_log
from app.rag.query.web_search_service import search_by_web
from app.shared.utils.task_utils import add_done_task, add_failed_task, add_running_task

@node_log("node_web_search_mcp")
def node_web_search_mcp(state:QueryGraphState):
    """
    节点功能：调用外部搜索引擎补充信息
    """
    node_name = sys._getframe().f_code.co_name
    add_running_task(state["session_id"], node_name, state.get("is_stream"))
    state = search_by_web(state)
    recall_errors = state.get("recall_errors") or {}
    if node_name in recall_errors:
        add_failed_task(state["session_id"], node_name, state.get("is_stream"))
        return {
            "web_search_docs": state.get("web_search_docs"),
            "recall_errors": {node_name: recall_errors[node_name]},
        }
    add_done_task(state["session_id"], node_name, state.get("is_stream"))
    return {
        "web_search_docs": state.get("web_search_docs")
    }

if __name__ == "__main__":
    test_state = {
        "session_id": "xxxx",
        "is_stream": False,
        "rewritten_query": "HAK 180 在出厂默认状态下，若想在纸张上只把烫金膜转印到顶部 50 mm–170 mm 的局部区域，应在操作面板上如何设置",
    }
    result_state = node_web_search_mcp(test_state)
    print(result_state)