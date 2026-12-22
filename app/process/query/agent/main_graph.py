from langgraph.constants import START, END
from langgraph.graph import StateGraph

from app.process.query.agent.nodes.node_item_name_confirm import node_item_name_confirm
from app.process.query.agent.nodes.node_search_embedding  import node_search_embedding
from app.process.query.agent.nodes.node_search_embedding_hyde import node_search_embedding_hyde
from app.process.query.agent.nodes.node_web_search_mcp import node_web_search_mcp
from app.process.query.agent.nodes.node_rrf import node_rrf
from app.process.query.agent.nodes.node_rerank import node_rerank
from app.process.query.agent.nodes.node_answer_output import node_answer_output
from app.process.query.agent.state import QueryGraphState
from app.shared.runtime.logger import logger

graph_builder = StateGraph(state_schema=QueryGraphState)

graph_builder.add_node(node_item_name_confirm)
graph_builder.add_node(node_search_embedding)
graph_builder.add_node(node_search_embedding_hyde)
graph_builder.add_node(node_web_search_mcp)
graph_builder.add_node(node_rrf)
graph_builder.add_node(node_rerank)
graph_builder.add_node(node_answer_output)

def after_node_item_name_confirm(state:QueryGraphState):
    if state['answer']:
        logger.info(f"node_item_name_confirm节点没有确认item_name,直接输出answer")
        return "node_answer_output"
    logger.info(f"node_item_name_confirm节点确认了item_name为:{state['item_names']},进行多路召回")
    return "node_search_embedding","node_search_embedding_hyde","node_web_search_mcp"


graph_builder.add_edge(START,"node_item_name_confirm")
graph_builder.add_conditional_edges(
    "node_item_name_confirm",
    after_node_item_name_confirm,
    {
        "node_answer_output":"node_answer_output",
        "node_search_embedding":"node_search_embedding",
        "node_search_embedding_hyde":"node_search_embedding_hyde",
        "node_web_search_mcp":"node_web_search_mcp",
    }
)

graph_builder.add_edge("node_search_embedding","node_rrf")
graph_builder.add_edge("node_search_embedding_hyde","node_rrf")
graph_builder.add_edge("node_web_search_mcp","node_rrf")
graph_builder.add_edge("node_rrf","node_rerank")
graph_builder.add_edge("node_rerank","node_answer_output")
graph_builder.add_edge("node_answer_output",END)





query_graph = graph_builder.compile()
# query_graph.get_graph().print_ascii()