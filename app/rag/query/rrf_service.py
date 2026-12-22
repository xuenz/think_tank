from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import ITEM_NAME_OPTIONS_TOPK, RRF_FUSION_TOPK, RRF_K
from app.shared.runtime.logger import logger, step_log


@step_log("get_data_and_validate")
def get_data_and_validate(state: QueryGraphState):
    embedding_chunks = state["embedding_chunks"]
    hyde_embedding_chunks = state["hyde_embedding_chunks"]

    if not embedding_chunks or not hyde_embedding_chunks:
        logger.error(f"embedding_chunks或hyde_embedding_chunks为空,多路融合无法继续,提前终止!")
        raise ValueError(f"embedding_chunks或hyde_embedding_chunks为空,多路融合无法继续,提前终止!")
    return embedding_chunks, hyde_embedding_chunks


@step_log("reciprocal_rank_fusion")
def reciprocal_rank_fusion(multi_chunks: list[tuple[float, list]]):
    score_dict = {}
    chunk_dict = {}
    for bias, chunks in multi_chunks:
        for rank, chunk in enumerate(chunks):
            chunk_id = chunk.get("chunk_id")
            score_dict[chunk_id] = score_dict.get(chunk_id, 0.0) + 1 / (RRF_K + rank) * bias
            chunk_dict[chunk_id] = chunk
    chunk_list = []
    for chunk_id, score in score_dict.items():
        chunk_dict[chunk_id]["distance"] = score
        chunk_list.append(chunk_dict[chunk_id])
    chunk_list.sort(key=lambda x: x.get("distance", 0), reverse=True)
    logger.info(f"多路融合后rrf结果列表为:{chunk_list}")
    return chunk_list[:RRF_FUSION_TOPK]


@step_log("fuse_by_rrf")
def fuse_by_rrf(state: QueryGraphState) -> QueryGraphState:
    """
    RRF 融合服务：
    1. 合并来自不同检索源的文档列表
    2. 应用 RRF 算法消除分数差异
    3. 给出综合排名最高的文档列表（Top 10）
    4. 回写 rrf_chunks
    """
    embedding_chunks, hyde_embedding_chunks = get_data_and_validate(state)
    multi_chunks = [(0.8, embedding_chunks), (0.2, hyde_embedding_chunks)]
    rrf_chunks = reciprocal_rank_fusion(multi_chunks)
    state["rrf_chunks"] = rrf_chunks
    return state
