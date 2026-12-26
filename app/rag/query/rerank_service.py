from numbers import Real
from typing import Any

from langchain_core.output_parsers import StrOutputParser

from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import (
    ALL_RECALL_FAILED_ANSWER,
    NO_RESULT_FALLBACK_ANSWER,
    PARTIAL_FAILURE_NO_RESULT_ANSWER,
    RECALL_NODE_KEYS,
    RERANK_GAP_ABS,
    RERANK_GAP_RATIO,
    RERANK_MAX_INPUT_TOKENS,
    RERANK_MAX_TOPK,
    RERANK_MIN_SUMMARY_CHARS,
    RERANK_MIN_TOPK,
    RERANK_SUMMARY_CHAR_RATIO,
)
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger, step_log
from app.infra.model.model_providers import model_providers


@step_log("get_data_and_validate")
def get_data_and_validate(state) -> tuple[str, list, list]:
    web_search_docs = state.get("web_search_docs") or []
    rrf_chunks = state.get("rrf_chunks") or []
    rewritten_query = state.get("rewritten_query") or state.get("original_query") or ""

    if not rewritten_query:
        logger.error("rewritten_query与original_query均为空,合并重排无法继续,提前终止")
        raise ValueError("rewritten_query为空,合并重排无法继续,提前终止")
    if not rrf_chunks and not web_search_docs:
        logger.warning("rrf_chunks与web_search_docs均为空,交由后续按recall_errors区分空召回或故障")
    elif not rrf_chunks:
        logger.warning("rrf_chunks为空,降级仅使用联网搜索结果进行重排")
    elif not web_search_docs:
        logger.warning("web_search_docs为空,降级仅使用本地RRF融合结果进行重排")
    return rewritten_query, rrf_chunks, web_search_docs


@step_log("merge_rrf_and_web")
def merge_rrf_and_web(rrf_chunks: list[dict[str, Any]], web_search_docs: list[dict[str, Any]]) -> list[dict]:
    # rrf_chunks: [{chunk_id,title,file_title,parent_title,part,item_name,content,type,distance},{},{}]
    # web_search_docs:[{title,content,url,type}]
    # 定义一个
    total_list = []
    total_list.extend(rrf_chunks)
    total_list.extend(web_search_docs)
    logger.info(f"合并rrf融合的chunk和网络搜索的chunk之后总列表长度为:{len(total_list)}")
    return total_list


@step_log("create_question_answer_pair")
def create_question_answer_pair(total_list: list[dict], rewritten_query: str) -> list[tuple[str, str]]:
    question_answer_pair = []
    content_list = [item.get("content", "") for item in total_list]
    query_token_number = model_providers.compute_token_number(rewritten_query)
    for content in content_list:
        limit: int = max(RERANK_MIN_SUMMARY_CHARS,
                         int((RERANK_MAX_INPUT_TOKENS - query_token_number) * RERANK_SUMMARY_CHAR_RATIO))
        token_number = model_providers.compute_token_number(content)
        if token_number + query_token_number > RERANK_MAX_INPUT_TOKENS:
            logger.debug(f"切块内容{content}长度大于重排序模型上下文窗口大小,调用模型进行压缩!")
            compress_prompt = load_prompt("rerank_text_refine",
                                          question=rewritten_query,
                                          answer=content,
                                          limit=limit
                                          )
            llm = model_providers.llm_model()
            chain = llm | StrOutputParser()
            logger.debug(f"压缩之前的answer长度为:{len(content)},内容为{content}")
            content = chain.invoke(compress_prompt)
            logger.debug(f"压缩之后的answer长度为:{len(content)},内容为{content}")
        question_answer_pair.append((rewritten_query, content))
    return question_answer_pair


@step_log("call_reranker_compute_scores")
def call_reranker_compute_scores(question_answer_pair: list[tuple[str, str]]) -> list[float]:
    """
    嵌入式模型:稠密向量进行归一化处理 ip/cosine
    混合检索: WeightReranker(,归一化=True)  ->  0-1
    reranker:归一化,方便后续算断崖
    """
    scores_list = model_providers.compute_scores(question_answer_pair)
    if isinstance(scores_list, Real) and not isinstance(scores_list, bool):
        scores_list = [float(scores_list)]
    elif scores_list is None:
        scores_list = []
    logger.info(f"已经完成{question_answer_pair}的数据打分,分值为:\n{scores_list}")
    return scores_list


@step_log("set_merge_score_and_sort")
def set_merge_score_and_sort(scores_list: list[float], total_list: list[dict]):
    for i in range(len(scores_list)):
        total_list[i]["score"] = scores_list[i]
    logger.info(f"完成分数回填：{total_list}")
    total_list.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    logger.info(f"完成分数排序后的数据：{total_list}")


@step_log("dynamic_top_k")
def dynamic_top_k(total_list: list[dict]) -> list[dict]:
    """
    # 动态截取chunk数 最多10个
    RERANK_MAX_TOPK: int = 10
    # 最少1个
    RERANK_MIN_TOPK: int = 1
    # 断崖的百分比
    RERANK_GAP_RATIO: float = 0.2   (前-后)/ 前 = 百分比
    # 断崖分数绝对值
    RERANK_GAP_ABS: float = 0.2    前-后 = 断崖分
    """
    # max_k 可能大于长度
    max_k = min(RERANK_MAX_TOPK, len(total_list))
    min_k = RERANK_MIN_TOPK
    # 整个过程没有断崖
    number = max_k
    for i in range(min_k - 1, max_k - 1):
        pre_score = total_list[i].get("score", 0.0)
        cur_score = total_list[i + 1].get("score", 0.0)
        abs_score = pre_score - cur_score
        ratio_score = abs_score / (pre_score + 1e-7)
        if ratio_score > RERANK_GAP_RATIO or abs_score > RERANK_GAP_ABS:
            number = i + 1
            logger.info(f"检查发现存在断崖,前一个位置分数为:{pre_score},当前位置分数为{cur_score},截取数量为{number}")
            break
    reranked_docs = total_list[:number]
    return reranked_docs


@step_log("rerank_documents")
def rerank_documents(state: QueryGraphState) -> QueryGraphState:
    """
    重排序服务：
    1. 合并 RRF 和 Web Search 的文档
    2. 使用 BGE Reranker 模型计算相关性得分
    3. 根据得分动态截断，智能截取 TopK
    4. 回写 reranked_docs
    """
    rewritten_query, rrf_chunks, web_search_docs = get_data_and_validate(state)
    total_list = merge_rrf_and_web(rrf_chunks, web_search_docs)
    if not total_list:
        recall_errors = state.get("recall_errors") or {}
        all_failed = all(k in recall_errors for k in RECALL_NODE_KEYS)
        state["reranked_docs"] = []
        if all_failed:
            logger.error(f"三路检索全部异常,写入服务不可用提示: recall_errors={recall_errors}")
            state["answer"] = ALL_RECALL_FAILED_ANSWER
        elif recall_errors:
            logger.warning(f"部分检索异常且其余来源无命中,写入部分故障提示: recall_errors={recall_errors}")
            state["answer"] = PARTIAL_FAILURE_NO_RESULT_ANSWER
        else:
            state["answer"] = NO_RESULT_FALLBACK_ANSWER
        return state
    question_answer_pair = create_question_answer_pair(total_list, rewritten_query)
    scores_list = call_reranker_compute_scores(question_answer_pair)
    set_merge_score_and_sort(scores_list, total_list)

    # 动态截取topK
    reranked_docs = dynamic_top_k(total_list)
    state["reranked_docs"] = reranked_docs
    return state
