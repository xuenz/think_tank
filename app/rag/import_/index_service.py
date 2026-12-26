from pymilvus import DataType, MilvusClient, has_collection

from app.process.import_.agent.state import ImportGraphState
from app.infra.milvus.VectorStore import milvus_gateway
from app.shared.runtime.logger import logger
from app.shared.utils.escape_milvus_string_utils import escape_milvus_string

_VARCHAR_BYTE_LIMITS = {
    "file_title": 512,
    "item_name": 512,
    "title": 512,
    "parent_title": 512,
    "part": 512,
    "content": 8192,
}
_QUERY_OLD_IDS_LIMIT = 16384


def _truncate_utf8_bytes(value, max_bytes: int, field_name: str):
    """按 UTF-8 字节上限安全截断字符串，避免劈裂多字节中文字符。"""
    if value is None:
        return None
    text = str(value)
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore")
    logger.warning(
        f"字段 {field_name} UTF-8字节数({len(encoded)})超过Milvus上限({max_bytes})，已安全截断至{len(truncated.encode('utf-8'))}字节"
    )
    return truncated


def _sanitize_chunk_varchar_fields(chunk: dict) -> dict:
    sanitized = dict(chunk)
    for field_name, max_bytes in _VARCHAR_BYTE_LIMITS.items():
        if field_name in sanitized and sanitized[field_name] is not None:
            sanitized[field_name] = _truncate_utf8_bytes(sanitized[field_name], max_bytes, field_name)
    return sanitized


def prepare_milvus_chunks_collection():
    milvus_client:MilvusClient = milvus_gateway.milvus_client

    # 如果这个milvus客户端中存在chunks集合
    has_chunks_collection = milvus_client.has_collection(
        collection_name=milvus_gateway.chunk_collection_name
    )
    if has_chunks_collection:
        milvus_client.load_collection(collection_name=milvus_gateway.chunk_collection_name)
        return


    # 创建schema
    milvus_schema = milvus_client.create_schema(
        auto_id = True,
        enable_dynamic_field=True,
    )

    milvus_schema.add_field(field_name='chunk_id',datatype=DataType.INT64,is_primary=True)
    milvus_schema.add_field(field_name='file_title',datatype=DataType.VARCHAR,max_length=512,nullable=True)
    milvus_schema.add_field(field_name='item_name',datatype=DataType.VARCHAR,max_length=512,nullable=True)
    milvus_schema.add_field(field_name='title',datatype=DataType.VARCHAR,max_length=512,nullable=True)
    milvus_schema.add_field(field_name='parent_title',datatype=DataType.VARCHAR,max_length=512,nullable=True)
    milvus_schema.add_field(field_name='part',datatype=DataType.VARCHAR,max_length=512,nullable=True)
    milvus_schema.add_field(field_name='content',datatype=DataType.VARCHAR,max_length=8192,nullable=True)
    milvus_schema.add_field(field_name='dense_vector',datatype=DataType.FLOAT16_VECTOR,dim=1024)
    milvus_schema.add_field(field_name='sparse_vector',datatype=DataType.SPARSE_FLOAT_VECTOR)

    # 建立索引
    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name='dense_vector',
        index_name='dense_index',
        index_type='HNSW',
        metric_type="COSINE",
        params={
            "M":64,
            "efConstruction":100,
        }
    )
    index_params.add_index(
        field_name='sparse_vector',
        index_name='sparse_index',
        index_type='SPARSE_INVERTED_INDEX',
        metric_type="IP",
        params={
            "inverted_index_algo":"DAAT_MAXSCORE"
        }
    )
    index_params.add_index(
        field_name='item_name',
        index_name='item_name_index',
        index_type="INVERTED",
    )

    milvus_client.create_collection(
        collection_name=milvus_gateway.chunk_collection_name,
        schema=milvus_schema,
        index_params=index_params
    )

    milvus_client.load_collection(collection_name=milvus_gateway.chunk_collection_name)

def insert_chunks_into_collection(file_title, chunks):
    if not chunks:
        logger.warning(f"文件 {file_title} 待入库chunks为空,跳过Milvus写入")
        return

    milvus_client = milvus_gateway.milvus_client
    escaped_file_title = escape_milvus_string(file_title)
    filter_expr = f'file_title == "{escaped_file_title}"'

    # 1. 插入前先做 UTF-8 字节上限校验/截断（不破坏原始字典引用）
    sanitized_chunks = [_sanitize_chunk_varchar_fields(chunk) for chunk in chunks]

    # 2. 先查询旧数据的主键列表（暂不删除，避免 insert 失败导致旧索引丢失）
    old_rows = milvus_client.query(
        collection_name=milvus_gateway.chunk_collection_name,
        filter=filter_expr,
        output_fields=["chunk_id"],
        limit=_QUERY_OLD_IDS_LIMIT,
    )
    old_ids = [row["chunk_id"] for row in (old_rows or []) if "chunk_id" in row]

    # 3. 插入新数据
    res = milvus_client.insert(
        collection_name=milvus_gateway.chunk_collection_name,
        data=sanitized_chunks
    )

    insert_count = res.get('insert_count', 0)
    logger.info(f"元数据条数为:{len(chunks)},成功向集合{milvus_gateway.chunk_collection_name}中添加{insert_count}条数据")

    # 4. 仅当新数据全部插入成功后，回写 chunk_id 并按主键精准删除旧数据
    if len(chunks) == insert_count:
        ids = res.get('ids') or []
        for i in range(min(len(chunks), len(ids))):
            chunks[i]['chunk_id'] = ids[i]
        if old_ids:
            try:
                milvus_client.delete(
                    collection_name=milvus_gateway.chunk_collection_name,
                    ids=old_ids
                )
                logger.info(f"新chunks全部插入成功,已清理file_title={file_title}的旧记录{len(old_ids)}条")
            except Exception as e:
                logger.warning(f"新chunks已成功插入,但清理旧记录失败(old_ids={len(old_ids)}): {e}")
    else:
        logger.warning(
            f"原数据未全部插入向量数据库中({insert_count}/{len(chunks)}),保留旧记录{len(old_ids)}条避免数据丢失"
        )



def index_chunks(state: ImportGraphState) -> ImportGraphState:
    """
    入库服务：
    1. 准备集合 schema 和索引（保持默认 FLOAT16_VECTOR）
    2. 对 VARCHAR 字段执行 UTF-8 字节长度校验与安全截断
    3. 先查询旧 chunk_id，再插入新 chunks；全部插入成功后按主键删除旧数据
    4. 回写 chunk_id 等入库结果
    """
    chunks = state['embeddings_content']
    file_title = state["file_title"]
    prepare_milvus_chunks_collection()
    insert_chunks_into_collection(file_title,chunks)
    state['chunks'] = chunks

    return state