
from langchain_core.output_parsers import StrOutputParser
from pymilvus import DataType

from app.infra.milvus.VectorStore import milvus_gateway
from app.shared.runtime.logger import logger
from langchain_core.messages import HumanMessage
from app.infra.model.model_providers import model_providers
from app.process.import_.agent.state import ImportGraphState
from app.shared.runtime.load_prompt import load_prompt
from app.shared.utils.escape_milvus_string_utils import escape_milvus_string

def validate_chunks_and_title(state:ImportGraphState):
    chunks = state.get('chunks',None)
    file_title = state.get('file_title',None)

    if not chunks:
        logger.error(f"chunks列表为空,业务无法继续,提前终止")
        raise ValueError(f"chunks列表为空,业务无法继续,提前终止")
    if not file_title:
        file_title = 'default_title'
        logger.error(f"file_title为空,业务无法继续,提前终止")

    return chunks,file_title


def call_model_recognition_item_name(chunks,file_title) -> str:
    llm = model_providers.llm_model()
    context = ""
    for chunk in chunks[:5]:
        parent_title = chunk.get('title')
        content = chunk.get('content')
        context = context + f"标题:{parent_title},内容:{content}"

    prompt = load_prompt("item_name_recognition",file_title=file_title,context=context)
    messages = [HumanMessage(content=prompt)]
    chain = llm | StrOutputParser()
    item_name = chain.invoke(messages)

    if not item_name:
        logger.info(f"item_name没有识别到,使用file_title:{file_title}进行默认赋值")
        item_name = file_title
    return item_name

def prepare_milvus_collection():
    milvus_client = milvus_gateway.milvus_client

    # 检查该集合是否存在
    has_item_name_collection = milvus_client.has_collection(
        collection_name=milvus_gateway.item_name_collection_name
    )
    if has_item_name_collection:
        milvus_client.load_collection(collection_name=milvus_gateway.item_name_collection_name)
        logger.info(f"{milvus_gateway.item_name_collection_name}这个集合已经存在无需创建")
        return

    schema = milvus_client.create_schema(
        auto_id=True, # 自动生成主键
        enable_dynamic_field=True # 允许插入在定义schema时没有的字段
    )
    # pk file_title  item_name  dense_vector  sparse_vector
    schema.add_field(field_name='pk',datatype=DataType.INT64,is_primary=True)
    schema.add_field(field_name='file_title',datatype=DataType.VARCHAR,max_length=512,nullable=True)
    schema.add_field(field_name='item_name',datatype=DataType.VARCHAR,max_length=512,nullable=True)
    schema.add_field(field_name='dense_vector',datatype=DataType.FLOAT16_VECTOR,dim=1024) # 开启了gpu加速,使用FLOAT16_VECTOR 若未开启则使用FLOAT_VECTOR
    schema.add_field(field_name='sparse_vector',datatype=DataType.SPARSE_FLOAT_VECTOR)

    """
    根据需求创建索引 [提高查询效率]
    索引:加快查询速度
     索引是一个额外的高效数据类型
    创建索引的前提: 频繁查询的字段
    """
    index_params = milvus_client.prepare_index_params()
    # 稠密向量
    index_params.add_index(
        field_name="dense_vector",
        index_name="dense_index",
        index_type="HNSW", # 索引类型
        metric_type="COSINE",  # 向量相似度比较类型  稠密向量可选: 内积  cosine  L2
        params={
            "M": 64,  # Maximum number of neighbors each node can connect to in the graph
            "efConstruction": 100  # Number of candidate neighbors considered for connection during index construction
        }  # Index building params
    )
    """
    FLAT:全盘搜索,性能最差,召回率最高
    HNSW:效率介于上下两个之间,召回率也介于二者之间,数据分为若干图层,上层稀疏,下层密集
    IVF_FLAT: 效率高,召回率低,每个区有中心点,先根据中心点选中一个区域,在区域内使用FLAT检索
    """
    # 稀疏向量
    index_params.add_index(
        field_name="sparse_vector",
        index_name="sparse_index",
        index_type="SPARSE_INVERTED_INDEX",  # 索引类型 SPARSE_INVERTED_INDEX 倒排索引
        metric_type="IP",  # 向量相似度比较类型
        params={"inverted_index_algo":"DAAT_MAXSCORE"} # 优化跳过小值,直接计算大值区间
    )

    milvus_client.create_collection(
        collection_name=milvus_gateway.item_name_collection_name,
        schema=schema,
        index_params=index_params
    )
    milvus_client.load_collection(collection_name=milvus_gateway.item_name_collection_name)

def insert_into_milvus_collection(item_name,file_title):
    # 生成稠密和稀疏向量
    vector_dict = model_providers.generate_embeddings([item_name]) # 返回值为 dict[str,list[list或者dict]]
    dense_vector = vector_dict.get("dense")[0] # 返回的是一个list[list]，FLOAT16_VECTOR 需转为 float16 ndarray
    sparse_vector = vector_dict.get("sparse")[0] # list[dict]

    milvus_client = milvus_gateway.milvus_client

    # 先查看是否存在当前文件的item_name
    escaped_file_title = escape_milvus_string(file_title)
    milvus_client.delete(
        collection_name=milvus_gateway.item_name_collection_name,
        filter=f'file_title == "{escaped_file_title}"'
    )

    res = milvus_client.insert(
        collection_name=milvus_gateway.item_name_collection_name,
        data=[{
            'item_name':item_name,
            'file_title':file_title,
            'dense_vector':dense_vector,
            'sparse_vector':sparse_vector,
        }]
    )
    logger.info(f"成功插入{res['insert_count']}条信息,对应的主键:{res['ids']}")



def recognize_and_index_item_name(state: ImportGraphState) -> ImportGraphState:
    """
    主体识别服务：
    1. 基于 chunks 构造上下文
    2. 调用 LLM 识别 item_name
    3. 将 item_name 回填到 state 和 chunks
    4. 同步写入主体名称索引
    """

    # content=[{'type':"text","text":text}, {"type":image_url,"image_url":{"url":"data:mimetype;base64,xxx"}}]
    chunks,file_title = validate_chunks_and_title(state)
    item_name = call_model_recognition_item_name(chunks,file_title)
    for chunk in chunks:
        chunk['item_name'] = item_name
    state['chunks'] = chunks
    state['item_name'] = item_name

    prepare_milvus_collection()

    insert_into_milvus_collection(item_name, file_title)

    return state