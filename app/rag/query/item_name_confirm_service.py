from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from app.infra.milvus.VectorStore import milvus_gateway
from app.infra.model.model_providers import model_providers
from app.rag.query.config import QUERY_HISTORY_LIMIT, ITEM_NAME_CONFIRM_THRESHOLD, ITEM_NAME_OPTIONS_TOPK, \
    ITEM_NAME_CANDIDATE_THRESHOLD, HYBRID_SEARCH_LIMIT_NUMBER, HYBRID_SEARCH_RERANKER_WEIGHTS
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger, step_log

from app.process.query.agent.state import QueryGraphState
from app.shared.clients.mongo_history_utils import save_chat_message, get_recent_messages


# 校验输入参数 original_query 和  session_id
@step_log("get_data_and_validate")
def get_data_and_validate(state: QueryGraphState) -> tuple[str, str]:
    session_id = state.get("session_id")
    original_query = state.get("original_query")
    if not session_id:
        logger.error(f"session_id不存在,无法继续检索,提前终止")
        raise ValueError(f"session_id不存在,无法继续检索,提前终止")
    if not original_query:
        logger.error(f"original_query不存在,无法继续检索,提前终止")
        raise ValueError(f"original_query不存在,无法继续检索,提前终止")

    return session_id, original_query


# 查询有效聊天记录
@step_log("get_validate_history_message")
def get_validate_history_message(session_id: str) -> list:
    history_messages: list[dict] = get_recent_messages(session_id, limit=QUERY_HISTORY_LIMIT)
    if not history_messages:
        logger.debug(f"当前没有历史聊天记录,直接用问题进行item_name识别")
        return []
    validated_message = [
        message for message in history_messages
        if message.get("item_names") or message.get("candidate_items")
    ]
    return validated_message


class Answer(BaseModel):
    item_names: list[str] = Field(description="物品名称")
    rewritten_query: str = Field(description="重写后的问题")


@step_log("extract_item_name_and_rewrite_query")
def extract_item_name_and_rewrite_query(original_query: str, validated_message: list[dict]) -> dict[str, Any]:
    history_text = ""
    for i, message in enumerate(validated_message, 1):
        item_names = message.get("item_names") or []
        candidate_items = message.get("candidate_items") or []
        role = message.get("role", "")
        text = message.get("text", "")
        rewritten_query = message.get("rewritten_query", "")
        if role == 'user':
            if item_names:
                history_text += f"角色为{role},问题关联的item为{str(item_names)},原始问题为{text},问题重写后为{rewritten_query}\n"
            elif candidate_items:
                history_text += f"角色为{role},问题待确认的候选item为{str(candidate_items)},原始问题为{text},问题重写后为{rewritten_query}\n"
        else:
            if item_names:
                history_text += f"角色为{role},本次是关于问题:{rewritten_query[:100]}...的回答,回答为:{text},关联实体为:{item_names}\n"
            elif candidate_items:
                history_text += f"角色为{role},本次为反问确认,待确认候选实体为:{candidate_items},内容为:{text},对应问题改写为:{rewritten_query[:100]}\n"
    if not history_text:
        history_text = "无有效的聊天记录"
    combined_prompts = load_prompt("rewritten_query_and_itemnames", history_text=history_text, query=original_query)
    messages = [HumanMessage(content=combined_prompts)]

    llm = model_providers.llm_model(json_mode=True)
    chain = llm | JsonOutputParser(pydantic_object=Answer)

    result_dict = chain.invoke(input=messages)

    if "item_names" not in result_dict:
        logger.warning(f"{original_query}没有提取到item_names!")
        result_dict["item_names"] = []
    if "rewritten_query" not in result_dict:
        logger.warning(f"{original_query}没有完成问题重写!")
        result_dict["rewritten_query"] = original_query
    logger.info(
        f"模型从原问题和历史记录提取出的item_name为:{result_dict["item_names"]},重写的问题为:{result_dict["rewritten_query"]}")
    return result_dict


@step_log("query_milvus_item_names")
def query_milvus_item_names(item_names: list[str]) -> dict[str, list[dict[str, Any]]]:
    items_dict = {}
    embedding_result = model_providers.generate_embeddings(item_names)
    for i in range(len(item_names)):
        dense_vector = embedding_result.get('dense')[i]
        sparse_vector = embedding_result.get('sparse')[i]
        dense_req, sparse_req = milvus_gateway.create_requests(dense_vector, sparse_vector, expr=None,
                                                               limit=HYBRID_SEARCH_LIMIT_NUMBER * 2)
        result_list = milvus_gateway.hybrid_search(
            collection_name=milvus_gateway.item_name_collection_name,
            reqs=[dense_req, sparse_req],
            ranker_weights=HYBRID_SEARCH_RERANKER_WEIGHTS,
            norm_score=True,
            limit=HYBRID_SEARCH_LIMIT_NUMBER,
            output_fields=["item_name"]
        )
        # [{id:,distance:,entity:{item_name:}}]
        if result_list:
            items_dict[item_names[i]] = \
                [{"item_name": result.get("entity", {}).get("item_name", {}), "distance": result.get("distance", 0.0)}
                 for result in result_list[0]]
            logger.debug(f"{item_names[i]}检索限量数据库的结果为:{items_dict[item_names[i]]}")
    return items_dict


@step_log("select_item_names")
def select_item_names(items_dict) -> dict[str, list]:
    confirmed_list, optional_list = [], []
    for item_name, result_list in items_dict.items():
        milvus_confirmed_list = [result.get("item_name") for result in result_list if
                                 result.get("distance") >= ITEM_NAME_CONFIRM_THRESHOLD]
        if milvus_confirmed_list:
            logger.info(f"模型提取的{item_name}在milvus中检索到确定的item_name:{milvus_confirmed_list[0]}")
            confirmed_list.append(milvus_confirmed_list[0])
            continue

        milvus_optional_list = [result.get("item_name") for result in result_list \
                                if
                                ITEM_NAME_CONFIRM_THRESHOLD > result.get("distance") >= ITEM_NAME_CANDIDATE_THRESHOLD]
        if milvus_optional_list:
            logger.info(
                f"模型提取的{item_name}在milvus中没有检索到确定的item_name,但有可选的:{milvus_optional_list[:ITEM_NAME_OPTIONS_TOPK]}")
            optional_list.append(milvus_optional_list[:ITEM_NAME_OPTIONS_TOPK])
            continue

        logger.info(
            f"模型提取的{item_name}在milvus中没有检索到确定或者可选的item_name")
    return {
        "confirmed_list": confirmed_list,
        "optional_list": optional_list
    }


def _flatten_optional_items(optional_list: list[list[str]]) -> list[str]:
    flattened: list[str] = []
    for group in optional_list:
        for item in group:
            if item and item not in flattened:
                flattened.append(item)
    return flattened


@step_log("modify_state_by_dict")
def modify_state_by_dict(rewritten_query: str, selected_item_name: dict[str, list], state: QueryGraphState):
    confirmed_list: list[str] = selected_item_name.get("confirmed_list", [])
    optional_list: list[list] = selected_item_name.get("optional_list", [])
    # 确定
    if confirmed_list:
        state["rewritten_query"] = rewritten_query
        state["item_names"] = confirmed_list
        state["candidate_items"] = []
        logger.info(
            f"confirmed_list确认的列表有数据,直接确定item_names:{confirmed_list},rewritten_query:{rewritten_query}")
        return
    # 不确定
    if optional_list:
        candidate_items = _flatten_optional_items(optional_list)
        state["rewritten_query"] = rewritten_query
        state["candidate_items"] = candidate_items
        answer = f"本次提问没有明确关联的主体,查出可能为:{candidate_items},请你确认,再次提问!"
        state["answer"] = answer
        logger.info(f"optional_list可选的列表有数据!本次提问没有明确关联主体，查出可能为:{candidate_items}")
        return
    # 完全不确定
    state["candidate_items"] = []
    answer = f"本次提问没有任何可选的关联主体,请你确认,再次提问!"
    state["answer"] = answer
    logger.info(f"confirmed_list/optional_list列表没有数据!本次提问没有任何可选主体")
    return


@step_log("confirm_item_name")
def confirm_item_name(state: QueryGraphState) -> QueryGraphState:
    """
    意图确认服务：
    1. 结合历史对话提取商品名
    2. 将模糊问题改写为完整独立的精准问题
    3. 在 Milvus 向量库中进行混合搜索
    4. 根据评分高低自动对齐标准型号，或生成反问让用户手动确认
    5. 同步历史记录到 MongoDB
    """
    session_id, original_query = get_data_and_validate(state)
    validated_message = get_validate_history_message(session_id)
    result_dict = extract_item_name_and_rewrite_query(original_query, validated_message)

    selected_item_name = {}
    if result_dict.get("item_names"):
        # 调用数据库 查询item
        items_dict = query_milvus_item_names(result_dict.get("item_names", []))
        selected_item_name: dict[str, list] = select_item_names(items_dict)

    rewritten_query = result_dict.get("rewritten_query", "")
    modify_state_by_dict(rewritten_query, selected_item_name, state)

    save_chat_message(
        session_id=state.get("session_id"),
        role="user",
        text=state.get("original_query"),
        rewritten_query=state.get("rewritten_query"),
        item_names=state.get("item_names", []),
        image_urls=[],
        candidate_items=state.get("candidate_items", [])
    )

    return state
