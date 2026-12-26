from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import ITEM_NAME_OPTIONS_TOPK, RRF_FUSION_TOPK, RRF_K
from app.shared.runtime.logger import logger, step_log


@step_log("get_data_and_validate")
def get_data_and_validate(state: QueryGraphState) -> tuple[list, list]:
    embedding_chunks = state.get("embedding_chunks") or []
    hyde_embedding_chunks = state.get("hyde_embedding_chunks") or []

    if not embedding_chunks and not hyde_embedding_chunks:
        logger.warning("embedding_chunks与hyde_embedding_chunks均为空,跳过本地RRF融合,等待下游结合联网结果或兜底拒答")
    elif not embedding_chunks:
        logger.warning("embedding_chunks为空,降级仅使用hyde_embedding_chunks进行RRF融合")
    elif not hyde_embedding_chunks:
        logger.warning("hyde_embedding_chunks为空,降级仅使用embedding_chunks进行RRF融合")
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
    1. 合并来自本地多路检索源（向量、HyDE）的文档列表
    2. 支持单路为空时降级放行非空结果，两路皆空时返回空列表交由下游处理
    3. 应用 RRF 算法消除分数差异，给出综合排名最高的文档列表（Top 5，由 RRF_FUSION_TOPK 控制）
    4. 回写 rrf_chunks
    """
    embedding_chunks, hyde_embedding_chunks = get_data_and_validate(state)
    multi_chunks = [
        (bias, chunks)
        for bias, chunks in [(0.8, embedding_chunks), (0.2, hyde_embedding_chunks)]
        if chunks
    ]
    if not multi_chunks:
        state["rrf_chunks"] = []
        return state
    rrf_chunks = reciprocal_rank_fusion(multi_chunks)
    state["rrf_chunks"] = rrf_chunks
    return state
