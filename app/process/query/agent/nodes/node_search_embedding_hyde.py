import sys

from app.shared.runtime.logger import node_log
from app.rag.query.hyde_search_service import search_by_hyde
from app.shared.utils.task_utils import add_done_task, add_failed_task, add_running_task

@node_log("node_search_embedding_hyde")
def node_search_embedding_hyde(state):
    """
    节点功能：HyDE (Hypothetical Document Embedding)
    先让 LLM 生成假设性答案，再对答案进行向量检索，提高召回率。
    """
    node_name = sys._getframe().f_code.co_name
    add_running_task(state["session_id"], node_name, state.get("is_stream"))
    state = search_by_hyde(state)
    recall_errors = state.get("recall_errors") or {}
    if node_name in recall_errors:
        add_failed_task(state["session_id"], node_name, state.get("is_stream"))
        return {
            "hyde_embedding_chunks": state.get("hyde_embedding_chunks"),
            "recall_errors": {node_name: recall_errors[node_name]},
        }
    add_done_task(state["session_id"], node_name, state.get("is_stream"))
    return {
        "hyde_embedding_chunks":state.get("hyde_embedding_chunks")
    }


if __name__ == "__main__":
    mock_state = {
        "session_id": "test_hyde_session_001",
        "original_query": "华为擎云B530台式机快捷键怎么设置",
        "rewritten_query": "华为擎云B530台式机快捷键怎么设置",
        "item_names": ["华为擎云B530台式机"],
        "is_stream": False,
    }
    result = node_search_embedding_hyde(mock_state)
    print(result)