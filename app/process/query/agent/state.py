import copy
from typing import Annotated, TypedDict


def merge_dicts(left: dict[str, str], right: dict[str, str]) -> dict[str, str]:
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class QueryGraphState(TypedDict):
    session_id:str
    original_query:str

    embedding_chunks:list
    hyde_embedding_chunks:list
    web_search_docs:list

    rrf_chunks:list  # 问题直接匹配的chunks 和 重写问题匹配的chunks 融合
    reranked_docs:list # 重排后最终的top-k 文档

    prompt:str  # 组装好的提示词
    answer:str  # 最终生成的答案

    item_names:list[str]
    candidate_items:list[str]
    rewritten_query:str
    history:list  # 历史对话记录
    is_stream:bool
    image_urls:list[str]
    recall_errors:Annotated[dict[str,str], merge_dicts]

query_graph_default_state: QueryGraphState = {
    "session_id":"",
    "original_query":"",

    "embedding_chunks":[],
    "hyde_embedding_chunks":[],
    "web_search_docs":[],
    "rrf_chunks":[],
    "reranked_docs":[],

    "prompt":"",
    "answer":"",

    "item_names":[],
    "candidate_items":[],
    "rewritten_query":"",
    "history":[],
    "is_stream":False,
    "image_urls":[],
    "recall_errors":{}
}


def create_query_default_state(**override):
    state = copy.deepcopy(query_graph_default_state)
    state.update(override)
    return state


def get_query_default_state():
    return copy.deepcopy(query_graph_default_state)


def copy_query_state(state:QueryGraphState,**override):
    new_state = copy.deepcopy(state)
    new_state.update(override)
    return new_state

if __name__ == "__main__":
    # 测试
    state = create_query_default_state(
        session_id="test_001",
        original_query="华为P60怎么样?",
        is_stream=False
    )
    print("初始化状态：", state)

    # 复制状态
    new_state = copy_query_state(
        state,
        original_query="修改后的问题"
    )
    print("复制后的状态：", new_state)