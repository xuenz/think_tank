from typing import Any

from langchain_core.output_parsers import StrOutputParser

from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import RERANK_SUMMARY_CHAR_RATIO, RERANK_MAX_INPUT_TOKENS, RERANK_MIN_SUMMARY_CHARS, \
    RERANK_MAX_TOPK, RERANK_MIN_TOPK, RERANK_GAP_RATIO, RERANK_GAP_ABS
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger, step_log
from app.infra.model.model_providers import model_providers


@step_log("get_data_and_validate")
def get_data_and_validate(state) -> tuple[str, list, list]:
    web_search_docs = state.get("web_search_docs")
    rrf_chunks = state.get("rrf_chunks")
    rewritten_query = state.get("rewritten_query")

    if not web_search_docs or not rrf_chunks or not rewritten_query:
        logger.error("web_search_docs或rrf_chunks或rewritten_query值为空,合并无法继续,提前终止")
        raise ValueError("web_search_docs或rrf_chunks值为空,合并无法继续,提前终止")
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
    question_answer_pair = create_question_answer_pair(total_list, rewritten_query)
    scores_list = call_reranker_compute_scores(question_answer_pair)
    set_merge_score_and_sort(scores_list, total_list)

    # 动态截取topK
    reranked_docs = dynamic_top_k(total_list)
    state["reranked_docs"] = reranked_docs
    return state
