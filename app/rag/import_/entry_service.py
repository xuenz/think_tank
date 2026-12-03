from pathlib import Path

from app.process.import_.agent.state import ImportGraphState
from app.shared.runtime.logger import logger, step_log


@step_log('resolve_input_file')
def resolve_input_file(state: ImportGraphState) -> ImportGraphState:
    """
    入口识别服务：
    1. 校验 local_file_path
    2. 识别文件类型（PDF / Markdown）
    3. 回写 is_pdf_read_enabled / is_md_read_enabled
    4. 回写 pdf_path / md_path / file_title
    """
    local_file_path = state.get('local_file_path',None)
    # file_path 非空判断
    if not local_file_path:
        logger.error(f"local_file_path没有赋值,没有文件可以解析")
        raise ValueError(f"local_file_path没有赋值,没有文件可以解析")


    # 根据地址字符串判断文件类型
    if local_file_path.lower().endswith('.md'):
        state['md_path'] = local_file_path
        state['is_md_read_enabled'] = True
        state['pdf_path'] = None
        state['is_pdf_read_enabled'] = False
    elif local_file_path.lower().endswith('.pdf'):
        state['md_path'] = local_file_path
        state['is_md_read_enabled'] = True
        state['pdf_path'] = None
        state['is_pdf_read_enabled'] = False
    else:
        state['md_path'] = None
        state['is_md_read_enabled'] = False
        state['pdf_path'] = None
        state['is_pdf_read_enabled'] = False

    # 取出文件名
    local_file_path_obj = Path(local_file_path)
    file_title = local_file_path_obj.stem
    state['file_title'] = file_title
    return state