import copy
from typing import TypedDict


class ImportGraphState(TypedDict):
    # 每个文件对应唯一的task_id
    task_id:str
    # 输入的源文件地址
    local_file_path: str
    # 确定文件地址之后
    md_path:str|None  # 明确的md文件地址/后续处理完图片的md文件地址
    pdf_path:str|None

    # 判断是否是pdf 或者 md
    is_pdf_read_enabled:bool
    is_md_read_enabled:bool

    # pdf转换为md后保存的地址
    local_dir:str

    # 文件名
    file_title:str

    # 文档经过llm后生成的主体名称,多个文档可能主体一致
    item_name:str

    # md的文件内容
    md_content:str

    # 切块的内容,没有向量
    chunks:list[dict]
    # 切块的嵌入向量
    embeddings_content:list[dict]


import_graph_state = {
    "task_id":'',
    "local_file_path": '',
    "md_path":''  ,
    "pdf_path":'',
    "is_pdf_read_enabled":False,
    "is_md_read_enabled":False,
    "local_dir":'',
    "file_title":'',
    "item_name":'',
    "md_content":'',
    "chunks": [],
    "embeddings_content": [],
}

def create_custom_state(**overrides):
    state = copy.deepcopy(import_graph_state)
    state.update(overrides)
    return state


def get_default_state():
    state = copy.deepcopy(import_graph_state)
    return state
