from app.shared.runtime.logger import node_log
from app.shared.utils.task_utils import add_done_task, add_running_task
from app.process.import_.agent.state import ImportGraphState
from app.rag.import_.entry_service import resolve_input_file

@node_log("node_entry")
def node_entry(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 入口节点 (node_entry)
    为什么叫这个名字: 作为图的 Entry Point，负责接收外部输入并决定流程走向。
    """
    add_running_task(state["task_id"], "node_entry") # 记录节点状态 {task_id:[运行的节点]}
    state = resolve_input_file(state)
    add_done_task(state["task_id"], "node_entry") # 记录节点状态 {task_id:[完成的节点]}
    return state  # 全量返回有可能并发(同时修改)时出现冲突