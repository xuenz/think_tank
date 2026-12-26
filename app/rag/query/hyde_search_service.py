from typing import Any

from pymilvus import AnnSearchRequest

from app.infra.milvus.VectorStore import milvus_gateway
from app.infra.model.model_providers import model_providers
from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import HYBRID_SEARCH_LIMIT_NUMBER, HYBRID_SEARCH_RERANKER_WEIGHTS
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import step_log, logger
from app.shared.utils.escape_milvus_string_utils import escape_milvus_string


@step_log("get_data_and_validate")
def get_data_and_validate(state) -> tuple[str, list[str]]:
    rewritten_query = state.get("rewritten_query")
    item_names = state.get("item_names")
    if not rewritten_query:
        original_query = state.get("original_query")
        rewritten_query = original_query
        logger.warning(f"重写问题不存在,将用原始问题替换:{original_query}")
    if not item_names:
        logger.warning(f"items列表不存在,提前终止!")
        raise ValueError(f"重写问题不存在,提前终止!")
    return rewritten_query, item_names

@step_log("hyde_answer_generate")
def hyde_answer_generate(rewritten_query:str)->str:
    llm = model_providers.llm_model()
    hyde_prompt = load_prompt("hyde_prompt",rewritten_query=rewritten_query)
    resp =llm.invoke(input=hyde_prompt)
    return resp.content

@step_log("chunks_retrival")
def chunks_retrival(rewritten_query: str, model_answer:str,item_names: list[str]) -> list[dict[str, Any]]:
    embedding_dict = model_providers.generate_embeddings([rewritten_query+model_answer])
    dense_vector = embedding_dict['dense'][0]
    sparse_vector = embedding_dict['sparse'][0]
    escaped_items = ", ".join(f'"{escape_milvus_string(name)}"' for name in item_names)
    reqs: list[AnnSearchRequest] = milvus_gateway.create_requests(
        dense_vector,
        sparse_vector,
        expr=f'item_name in [{escaped_items}]',
        limit=HYBRID_SEARCH_LIMIT_NUMBER * 2
    )
    chunks_retrival_result = milvus_gateway.hybrid_search(
        collection_name=milvus_gateway.chunk_collection_name,
        reqs=reqs,
        ranker_weights=HYBRID_SEARCH_RERANKER_WEIGHTS,
        norm_score=True,
        limit=HYBRID_SEARCH_LIMIT_NUMBER,
        output_fields=["chunk_id", "file_title", "parent_title", "title", "part", "item_name", "content"]
    )

    if chunks_retrival_result is None:
        raise RuntimeError("Milvus混合搜索执行失败(返回None)")
    if chunks_retrival_result:
        logger.info(f"hyde问题:{"问题:\n"+rewritten_query+"回答:\n"+model_answer},在向量数据库中检索到了{len(chunks_retrival_result[0])}条相关的chunk,chunk分别为:{chunks_retrival_result[0]}")
        return chunks_retrival_result[0]
    logger.info(f"hyde问题:{rewritten_query+"\n回答:\n"+model_answer},在向量数据库中没有检索到相关的chunk")
    return []


@step_log("process_retrival_result")
def process_retrival_result(chunks_retrival_result: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hyde_chunks = []
    for chunk in chunks_retrival_result:
        entity = chunk["entity"]
        distance = chunk["distance"]
        entity['distance'] = distance
        entity['type'] = "hyde"
        hyde_chunks.append(entity)
    return hyde_chunks

@step_log("search_by_hyde")
def search_by_hyde(state: QueryGraphState) -> QueryGraphState:
    """
    HyDE 检索服务：
    1. 让 LLM 基于问题虚构一个"理想答案"
    2. 对这个假设性答案进行向量化
    3. 用答案向量在 Milvus 中检索真实文档
    4. 回写 hyde_embedding_chunks
    """
    rewritten_query, item_names = get_data_and_validate(state)
    try:
        model_answer = hyde_answer_generate(rewritten_query)
        chunks_retrival_result = chunks_retrival(rewritten_query, model_answer, item_names)
        hyde_chunks = process_retrival_result(chunks_retrival_result)
        state["hyde_embedding_chunks"] = hyde_chunks
    except Exception as e:
        logger.warning(f"HyDE检索失败,降级为空列表继续后续流程: {e}")
        state["hyde_embedding_chunks"] = []
        state["recall_errors"] = {"node_search_embedding_hyde": f"{type(e).__name__}: {e}"}
    return state