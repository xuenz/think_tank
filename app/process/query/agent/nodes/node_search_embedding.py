import sys

from app.process.query.agent.state import QueryGraphState
from app.shared.runtime.logger import node_log
from app.rag.query.embedding_search_service import search_by_embedding
from app.shared.utils.task_utils import add_done_task, add_failed_task, add_running_task

@node_log("node_search_embedding")
def node_search_embedding(state:QueryGraphState):
    """
    节点功能：进行向量内容检索
    """
    node_name = sys._getframe().f_code.co_name
    add_running_task(state["session_id"], node_name, state.get("is_stream"))
    state = search_by_embedding(state)
    recall_errors = state.get("recall_errors") or {}
    if node_name in recall_errors:
        add_failed_task(state["session_id"], node_name, state.get("is_stream"))
        return {
            "embedding_chunks": state.get("embedding_chunks"),
            "recall_errors": {node_name: recall_errors[node_name]},
        }
    add_done_task(state["session_id"], node_name, state.get("is_stream"))
    return {
        "embedding_chunks":state.get("embedding_chunks")
    }

if __name__ == "__main__":
    test_state = {
        "session_id": "test_search_embedding_001",
        "rewritten_query": "华为擎云B530台式机快捷键怎么设置",
        "item_names": ["华为擎云B530台式机"],
        "is_stream": False,
    }
    result = node_search_embedding(test_state)
    print(result)