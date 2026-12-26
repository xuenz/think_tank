from pymilvus import DataType, MilvusClient, has_collection

from app.process.import_.agent.state import ImportGraphState
from app.infra.milvus.VectorStore import milvus_gateway
from app.shared.runtime.logger import logger
from app.shared.utils.escape_milvus_string_utils import escape_milvus_string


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

def insert_chunks_into_collection(file_title,chunks):

    # 如果 集合 中存在该file_title的chunk块 先删除
    milvus_client = milvus_gateway.milvus_client
    escaped_file_title = escape_milvus_string(file_title)
    milvus_client.delete(
        collection_name=milvus_gateway.chunk_collection_name,
        filter=f'file_title == "{escaped_file_title}"'
    )


    res = milvus_client.insert(
        collection_name=milvus_gateway.chunk_collection_name,
        data=chunks
    )

    logger.info(f"元数据条数为:{len(chunks)},成功向集合{milvus_gateway.chunk_collection_name}中添加{res['insert_count']}条数据")
    # 主键回显
    if len(chunks) == res.get('insert_count'):
        ids = res.get('ids')
        for i in range(len(chunks)):
            chunks[i]['chunk_id'] = ids[i]
    else:
        logger.warning(f"原数据未全部插入向量数据库中,两者数量不等,请检查处理")



def index_chunks(state: ImportGraphState) -> ImportGraphState:
    """
    入库服务：
    1. 准备集合 schema 和索引
    2. 根据 item_name 删除旧数据
    3. 批量插入新的 chunks
    4. 回写 chunk_id 等入库结果
    """
    chunks = state['embeddings_content']
    file_title = state["file_title"]
    prepare_milvus_chunks_collection()
    insert_chunks_into_collection(file_title,chunks)
    state['chunks'] = chunks

    return state