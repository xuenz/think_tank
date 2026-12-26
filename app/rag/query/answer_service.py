from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
import re
from app.infra.model.model_providers import model_providers
from app.process.query.agent.state import QueryGraphState
from app.rag.query.config import QUERY_HISTORY_LIMIT, RECALL_NODE_KEYS, SUPPORTED_IMAGE_EXTENSIONS
from app.shared.clients import save_chat_message, get_recent_messages
from app.shared.runtime.load_prompt import load_prompt
from app.shared.utils.task_utils import add_done_task, add_running_task, push_to_session
from app.shared.utils.sse_utils import SSEEvent
from app.shared.runtime.logger import logger, step_log


@step_log("has_answer_in_state")
def has_answer_in_state(state: QueryGraphState) -> bool:
    answer = state.get("answer")
    item_names = state.get("item_names") or []
    candidate_items = state.get("candidate_items") or []
    reranked_docs = state.get("reranked_docs") or []
    recall_sources = [
        name
        for name, key in (
            ("向量检索", "embedding_chunks"),
            ("HyDE检索", "hyde_embedding_chunks"),
            ("联网搜索", "web_search_docs"),
        )
        if state.get(key)
    ]

    if answer:
        if not item_names:
            # 情形1：没有明确的 item_names，条件边直接跳过三路检索进入本节点
            if candidate_items:
                logger.info(
                    f"[情形1a] 没有明确的item_names(待确认候选:{candidate_items}),已跳过三路检索,直接输出反问确认:{answer}"
                )
            else:
                logger.info(
                    f"[情形1b] 没有明确的item_names(无候选主体),已跳过三路检索,直接输出提示:{answer}"
                )
        elif not recall_sources and not reranked_docs:
            # 情形3：有明确的 item_names，且三路检索全部为空，按 recall_errors 细分
            recall_errors = state.get("recall_errors") or {}
            if all(k in recall_errors for k in RECALL_NODE_KEYS):
                logger.error(
                    f"[情形3c] 有明确的item_names({item_names}),三路检索全部异常({list(recall_errors.keys())}),跳过模型生成与历史落库:{answer}"
                )
            elif recall_errors:
                logger.warning(
                    f"[情形3b] 有明确的item_names({item_names}),部分检索异常({list(recall_errors.keys())})且其余来源无命中,跳过模型生成并输出提示:{answer}"
                )
            else:
                logger.info(
                    f"[情形3a] 有明确的item_names({item_names}),三路检索均健康但0命中,跳过模型生成并输出拒答:{answer}"
                )
        else:
            # 防御分支：有明确的 item_names 且存在召回结果，但 state 已预置 answer
            logger.warning(
                f"[异常分支] 有明确的item_names({item_names})且存在召回结果(命中:{recall_sources},reranked_docs={len(reranked_docs)}),但state已包含前置answer,直接输出:{answer}"
            )
        return True

    if item_names:
        if recall_sources:
            logger.info(
                f"[情形2] 有明确的item_names({item_names}),三路检索至少一路非空(命中:{recall_sources}),正常调用模型生成答案并识别图片地址"
            )
        elif reranked_docs:
            logger.info(
                f"[情形2] 有明确的item_names({item_names}),已携带reranked_docs({len(reranked_docs)}条),正常调用模型生成答案并识别图片地址"
            )
        else:
            logger.warning(
                f"[异常分支] 有明确的item_names({item_names}),未检测到前置answer但三路检索与reranked_docs均为空,继续交由下游校验处理"
            )
    else:
        logger.warning(
            "[异常分支] 没有明确的item_names且state未包含前置answer,继续交由下游校验处理"
        )
    return False


@step_log("get_data_and_validate")
def get_data_and_validate(state) -> tuple:
    is_stream = state.get("is_stream")
    session_id = state.get("session_id")
    item_names = state.get("item_names")
    rewritten_query = state.get("rewritten_query")
    reranked_docs = state.get("reranked_docs")
    if is_stream is None or not session_id or not item_names or not rewritten_query or not reranked_docs:
        logger.error("session_id或者item_names或者rewritten_query或者reranked_docs为空，业务无法继续，提前终止!!")
        raise ValueError("session_id或者item_names或者rewritten_query或者reranked_docs为空，业务无法继续，提前终止!!")
    return is_stream, session_id, item_names, rewritten_query, reranked_docs


def _get_validate_history_message(session_id: str) -> list:
    history_messages: list[dict] = get_recent_messages(session_id, limit=QUERY_HISTORY_LIMIT)
    if not history_messages:
        logger.debug(f"当前没有历史聊天记录,直接用问题进行item_name识别")
        return []
    validated_message = [message for message in history_messages if message.get("item_names")]
    return validated_message


@step_log("create_model_prompt")
def create_model_prompt(reranked_docs: list[dict], session_id: str, query_item_names: list[str],
                        cur_rewritten_query: str) -> str:
    validated_message = _get_validate_history_message(session_id)
    history_text = ""
    for i, message in enumerate(validated_message, 1):
        item_names = message['item_names']
        role = message['role']
        text = message['text']
        rewritten_query = message['rewritten_query']
        if role == 'user':
            history_text += f"角色为{role},问题关联的item为{str(item_names)},原始问题为{text},问题重写后为{rewritten_query}\n"
        else:
            history_text += f"角色为{role},本次是关于问题:{rewritten_query[:100]}...的回答,回答为:{text},关联实体为:{item_names}\n"
    if not history_text:
        history_text = "无有效的聊天记录"

    context = ""
    # context:reranked_docs:[{chunk_id,file_title,title,parent_title,part,item_name,content,distance,type,url,score}]
    # 需要的属性: file_title  item_name  content  score  type
    # 参考切片 : 1. 来自文档:file_title  关联商品/实体:item_name   置信度: score来源本地数据库或者网络搜索\n
    #           内容: content \n\n
    for i, chunk in enumerate(reranked_docs, 1):
        if chunk.get("type") == "web":
            context += (f"参考网络切片{i}: 网页名:{chunk.get("title", "")},关联商品/实体:{chunk.get("item_name", "")},\
                        重排分数:{chunk.get("score", 0.0)},来源:网络搜索\n内容:{chunk.get("content", "")}\n\n")
        else:
            context += (
                f"参考本地数据库切片{i}: 文件名:{chunk.get("file_title", "")},关联商品/实体:{chunk.get("item_name", "")},\
                                    重排分数:{chunk.get("score", 0.0)},来源:本地数据库\n内容:{chunk.get("content", "")}\n\n")

    prompt = load_prompt("answer_out",
                         context=context,
                         history=history_text,
                         item_names=str(query_item_names),
                         question=cur_rewritten_query)
    logger.info(f"提示词拼接成功,内容为:{prompt}")
    return prompt


@step_log("call_model_create_answer")
def call_model_create_answer(prompt: str, session_id: str, is_stream: bool):
    llm = model_providers.llm_model()
    messages = [HumanMessage(content=prompt)]
    chains = llm | StrOutputParser()
    answer: str = ""
    if is_stream:
        chunks = chains.stream(messages)
        for chunk in chunks:
            answer += chunk
            push_to_session(session_id, SSEEvent.DELTA, {"delta": chunk})
    else:
        answer = chains.invoke(messages)
    return answer


@step_log("extract_image_urls_in_docs")
def extract_image_urls_in_docs(reranked_docs: list[dict]) -> list[str]:
    image_urls: list[str] = []
    image_re = re.compile(r"\!\[.*?\]\((.*?)\)")
    # url 是不是图片,后缀名
    # content 中用后缀名
    for chunk in reranked_docs:
        url = chunk.get("url", "")
        content = chunk.get("content", "")
        if url.endswith(SUPPORTED_IMAGE_EXTENSIONS):
            image_urls.append(url)
        content_image_urls: list[str] = image_re.findall(content)
        if content_image_urls:
            image_urls.extend(content_image_urls)
    logger.info(f"已完成图片识别,具体的数量为:{len(image_urls)}")
    return image_urls


@step_log("generate_answer")
def generate_answer(state: QueryGraphState) -> QueryGraphState:
    """
    答案生成服务：
    1. 检查前置答案（如有追问或拒绝回答，直接输出）
    2. 构建 Prompt（用户问题 + 历史对话 + TopK 文档）
    3. 调用 LLM 生成最终答案（支持流式推送）
    4. 从引用文档中提取图片 URL
    5. 写入 MongoDB 历史记录
    6. 回写 answer 和 image_urls
    """
    ""
    has_answer: bool = has_answer_in_state(state)
    recall_errors = state.get("recall_errors") or {}
    all_recall_failed = (
        has_answer
        and bool(state.get("item_names"))
        and not (state.get("reranked_docs") or [])
        and all(k in recall_errors for k in RECALL_NODE_KEYS)
    )
    if not has_answer:
        is_stream, session_id, query_item_names, rewritten_query, reranked_docs = get_data_and_validate(state)
        prompt = create_model_prompt(reranked_docs, session_id, query_item_names, rewritten_query)
        answer = call_model_create_answer(prompt, session_id, is_stream)
        image_urls = extract_image_urls_in_docs(reranked_docs)
        state["answer"] = answer
        state['image_urls'] = image_urls
    if all_recall_failed:
        logger.warning("[情形3c] 全链路召回故障,跳过写入MongoDB历史记录")
        return state
    save_chat_message(
        session_id=state.get("session_id"),
        role="assistant",
        text=state.get("answer"),
        rewritten_query=state.get("rewritten_query"),
        item_names=state.get("item_names", []),
        image_urls=state.get("image_urls", []),
        candidate_items=state.get("candidate_items", [])
    )
    return state


