import copy
from typing import Any
from app.shared.runtime.logger import logger, step_log
from app.process.import_.agent.state import ImportGraphState
from app.infra.model.model_providers import model_providers
from app.rag.import_.config import CHUNKS_SPLIT_BATCH_SIZE

@step_log("validate_item_name_and_chunks")
def validate_item_name_and_chunks(state:ImportGraphState)-> tuple[str,list[dict[str,Any]]]:
    file_title = state.get("file_title")
    item_name = state.get("item_name")
    chunks = state.get("chunks")
    if not item_name:
        item_name = file_title
        logger.warning(f"item_name不存在,用默认值{file_title}替换")
    if not chunks:
        logger.error(f"{file_title}对应chunks列表为空,业务无法继续,提前终止")
        raise ValueError(f"{file_title}对应chunks列表为空,业务无法继续,提前终止")

    return item_name,chunks

@step_log("batch_generate_vector")
def batch_generate_vector(item_name,chunks):

    # 批量将 chunks 转成向量, 5个chunk为一组
    content_list = []
    dense_vector_list = []
    sparse_vector_list = []
    for i,chunk in enumerate(chunks,1):
        merge_content = item_name + ":" + chunk['content']
        content_list.append(merge_content)
        if i % CHUNKS_SPLIT_BATCH_SIZE == 0:
            vector_dict = model_providers.generate_embeddings(content_list)
            dense_vector_list.extend(vector_dict.get("dense"))
            sparse_vector_list.extend(vector_dict.get("sparse"))
            content_list = []

    if content_list:
        vector_dict = model_providers.generate_embeddings(content_list)
        dense_vector_list.extend(vector_dict.get("dense"))
        sparse_vector_list.extend(vector_dict.get("sparse"))

    return dense_vector_list,sparse_vector_list


@step_log("generate_chunk_embeddings")
def generate_chunk_embeddings(state: ImportGraphState) -> ImportGraphState:
    """
    向量化服务：
    1. 读取 chunks
    2. 生成 dense_vector / sparse_vector
    3. 将向量结果补充回 chunks
    """
    item_name,chunks = validate_item_name_and_chunks(state)
    dense_vector_list, sparse_vector_list = batch_generate_vector(item_name,chunks)
    embeddings_content = copy.deepcopy(chunks)
    for i,chunk in enumerate(embeddings_content):
        chunk['dense_vector'] = dense_vector_list[i]
        chunk['sparse_vector'] = sparse_vector_list[i]

    state['embeddings_content'] = embeddings_content

    return state