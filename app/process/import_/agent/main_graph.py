from langgraph.constants import END
from langgraph.graph import StateGraph

from app.process.import_.agent.state import ImportGraphState

from app.process.import_.agent.nodes.node_entry import node_entry
from app.process.import_.agent.nodes.node_pdf_to_md import node_pdf_to_md
from app.process.import_.agent.nodes.node_md_img import node_md_img
from app.process.import_.agent.nodes.node_document_split import node_document_split
from app.process.import_.agent.nodes.node_item_name_recognition import node_item_name_recognition
from app.process.import_.agent.nodes.node_bge_embedding import node_bge_embedding
from app.process.import_.agent.nodes.node_import_milvus import node_import_milvus

from app.shared.runtime.logger import logger
# 1.创建图的构建对象


import_graph_builder = StateGraph(state_schema=ImportGraphState)

# 2.添加图节点
import_graph_builder.add_node(node_entry)
import_graph_builder.add_node(node_pdf_to_md)
import_graph_builder.add_node(node_md_img)
import_graph_builder.add_node(node_document_split)
import_graph_builder.add_node(node_item_name_recognition)
import_graph_builder.add_node(node_bge_embedding)
import_graph_builder.add_node(node_import_milvus)


# 3. 添加图的边
import_graph_builder.set_entry_point('node_entry')

# 定义条件边的路由函数
def after_node_entry(state:ImportGraphState)->str:
    if state.get('is_md_read_enabled',False):
        logger.info('传入文件地址为{},文件为md文件,跳转到node_md_img节点',state.get('local_file_path'))
        return 'node_md_img'
    if state.get('is_pdf_read_enabled',False):
        logger.info('传入文件地址为{},文件为pdf文件,跳转到node_pdf_to_md节点',state.get('local_file_path'))
        return 'node_pdf_to_md'
    logger.warning('传入文件地址为{},文件既不是md文件也不是pdf文件,无法解析,跳转到END节点',state.get('local_file_path'))
    return END

import_graph_builder.add_conditional_edges(
    source='node_entry',
    path=after_node_entry,
    path_map={
        'node_md_img':'node_md_img',
        'node_pdf_to_md':'node_pdf_to_md',
        END:END
    }
)

import_graph_builder.add_edge('node_pdf_to_md','node_md_img')
import_graph_builder.add_edge('node_md_img','node_document_split')
import_graph_builder.add_edge('node_document_split','node_item_name_recognition')
import_graph_builder.add_edge('node_item_name_recognition','node_bge_embedding')
import_graph_builder.add_edge('node_bge_embedding','node_import_milvus')
import_graph_builder.add_edge('node_import_milvus',END)


# 4. 编译对象
import_graph = import_graph_builder.compile()