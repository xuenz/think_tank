import json
import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.process.import_.agent.state import ImportGraphState
from pathlib import Path

from app.rag.import_.config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_MIN, CHUNK_MAX_SIZE
from app.shared.runtime.logger import logger, step_log


@step_log("validate_data_and_content")
def validate_data_and_content(state:ImportGraphState)-> tuple[Path,str,str]:
    """
    验证输入的md地址内容和文件名
    Args:
        state:

    Returns:

    """
    md_path = state.get('md_path',None)
    md_content = state.get('md_content',None)
    file_title = state.get('file_title',None)

    if not md_path:
        logger.error(f"md文件地址为空,业务无法继续,提前终止")
        raise ValueError(f"md文件地址为空,业务无法继续,提前终止")

    md_path_obj = Path(md_path)
    if not md_path_obj.is_file():
        logger.error(f"md地址指向的不是一个文件,业务无法继续,提前终止")
        raise FileNotFoundError(f"md地址指向的不是一个文件,业务无法继续,提前终止")

    if not md_content:
        logger.warning(f"md_content为空,将重新从文件中读取")
        md_content = md_path_obj.read_text(encoding='utf-8')
        state['md_content'] = md_content

    if not file_title:
        logger.error(f"文件名为空,将重新从文件中读取")
        file_title = md_path_obj.stem
        state['file_title'] = file_title

    # 统一更换换行符号 \r \r\n  -> \n  方便后面切割
    md_content = md_content.replace('\r\n','\n').replace('\r','\n')

    return md_path_obj,md_content,file_title


@step_log("split_document_by_title")
def split_document_by_title(md_content:str,file_title:str) -> list[dict[str,Any]]:
    """
    根据标题对md内容进行粗切割
    Args:
        md_content:
        file_title:

    Returns:

    """
    chunks:list[dict[str,Any]] = []

    is_code = False         # 是否在代码块中
    is_title = False    # 上一行是否是标题
    current_title:str = ''  # 当前正在处理的标题
    current_lines:list[str] = []   # 当前处理的标题下的内容

    title_match = re.compile(r"^\s*#{1,6}\s.+")

    md_content_lines = md_content.split('\n')
    for i,md_content_line in enumerate(md_content_lines,start=1):
        # 空行,普通行,
        # # 1.代码块  2.标题

        md_content_line = md_content_line.strip()
        # 空行
        if not md_content_line:
            logger.debug(f"按照标题{current_title}进行文档切片时,第{i}行为空行,跳过")
            continue

        # 代码块
        if md_content_line.startswith(('```','~~~')):
            is_code = not is_code
            current_lines.append(md_content_line)
            if is_code:
                logger.debug(f"按照标题{current_title}进行文档切片时,进入代码块")
            else:
                logger.debug(f"按照标题{current_title}进行文档切片时,离开代码块")
            continue

        # 标题行
        if not is_code and title_match.search(md_content_line):

            # 1.判断连续标题
            if is_title:
                n = len(current_title.split('\n'))
                current_title = current_title + '\n' + md_content_line
                current_lines.insert(n,md_content_line)
                is_title = True
                logger.debug(f"遇到连续标题,进行标题与当前行内容累加")
                continue

            # 2.判断孤儿数据  current_title 标题为空,但current_lines 不为空
            # 标题在前,内容在后
            if not current_title and current_lines:
                current_title = md_content_line
                current_lines.insert(0,md_content_line)
                is_title = True
                logger.debug(f"遇到孤儿数据,将内容整合进下一标题")
                continue

            # 3. 遇到新的标题 结算
            if current_lines:
                chunks.append(
                    {
                        'file_title':file_title,
                        'title':current_title,
                        'content':'\n'.join(current_lines)
                    }
                )

            current_title = md_content_line
            current_lines = [md_content_line]
            is_title = True
        else:
            # 普通行
            current_lines.append(md_content_line)
            is_title = False

    # 结算最后一个标题的内容
    # 可能整个文档没有title或者没有内容
    if current_lines:
        chunks.append(
            {
                'file_title':file_title,
                'title':current_title or "default",
                'content':'\n'.join(current_lines)
            }
        )

    return chunks


def _too_long_split(chunk):
    # 1.数据清洗
    title = chunk.get('title')
    content = chunk.get('content')
    clean_content = content[len(title)+1:]  # '\n' 长度为1个字符

    file_title = chunk.get("file_title")
    sub_chunks:list[dict[str,Any]] = []

    sub_content_prefix = title+'\n'
    # 2. 创建递归切割器
    spliter = RecursiveCharacterTextSplitter(
        separators=["\n\n","\n","。","！","？","；","，","、"],
        # separators=["\n\n","\n"],
        chunk_size=CHUNK_SIZE-len(sub_content_prefix),
        chunk_overlap=CHUNK_OVERLAP,
    )
    # 3.使用切割器进行切分
    for i,sub_content in enumerate(spliter.split_text(clean_content),start=1):
        sub_chunks.append(
            {
                "file_title":file_title,
                "title":f"{title}_{i}",
                "parent_title":title,
                "part":str(i),
                "content":sub_content_prefix+sub_content,
            }
        )
    logger.info(f"{title}标题对应的内容被切成了{len(sub_chunks)}块")
    return sub_chunks


def _too_short_merge(refine_chunks:list[dict[str,Any]]):
    """
    合并前提: 前指针 长度小于 400     前后指针是同一个parent_title 且不为空      合并后长度小于1000

    Args:
        refine_chunks:

    Returns:

    """
    logger.info(f"合并前chunk块数量为:{len(refine_chunks)}")
    final_chunks:list[dict[str,Any]] = []

    pre_chunk:dict[str,Any]|None = None
    for next_chunk in refine_chunks:
        if not pre_chunk:
            pre_chunk = next_chunk
            continue

        pre_content = pre_chunk.get('content')
        next_content = next_chunk.get('content')
        pre_parent_title = pre_chunk.get('parent_title',None)
        next_parent_title = next_chunk.get('parent_title',None)

        if len(pre_content) < CHUNK_MIN and pre_parent_title and next_parent_title and pre_parent_title==next_parent_title and len(pre_content + next_content[len(next_parent_title)+1:]) < CHUNK_MAX_SIZE:
            pre_chunk['content'] = pre_content + next_content[len(next_parent_title)+1:]
            pre_chunk['part'] = pre_chunk['part'] + '+' + next_chunk['part']
            logger.debug(f"{pre_chunk.get('title')}和next_chunk可以合并")
        else:
            final_chunks.append(pre_chunk)
            pre_chunk = next_chunk
            logger.debug(f"{pre_chunk.get('title')}和next_chunk不能合并")

    final_chunks.append(pre_chunk)
    logger.info(f"合并后chunk块数量为:{len(final_chunks)}")
    return final_chunks

@step_log("refine_split_or_merge_chunks")
def refine_split_or_merge_chunks(chunks:list[dict[str,Any]]) -> list[dict[str,Any]]:
    """

    Args:
        chunks:

    Returns:

    """
    logger.info(f"进行精细切割或者合并的原chunk数量为:{len(chunks)}")
    # 1.循环处理每个切块  超过600触发切割
    refine_chunks:list[dict[str,Any]] = []
    for chunk in chunks:
        if len(chunk.get('content')) > CHUNK_SIZE:
            refine_chunks.extend(_too_long_split(chunk))
            logger.debug(f"{chunk.get('title')}对应的切块内容大于600,触发二次切割")
        else:
            refine_chunks.append(chunk)
            logger.debug(f"{chunk.get('title')}对应的切块内容小于600,不触发二次切割")
    logger.info(f"对过长的chunk精细切割后的chunk数量为:{len(refine_chunks)}")
    # 2. 过短的内容进行合并处理
    refine_chunks = _too_short_merge(refine_chunks)
    logger.info(f"对过短的chunk合并后的chunk数量为:{len(refine_chunks)}")

    # 3. 对没处理的chunk进行属性补全, parent_title part
    for chunk in refine_chunks:
        if "parent_title" not in chunk:
            chunk['parent_title'] = chunk['title']
        if "part" not in chunk:
            chunk['part'] = '1'
    return refine_chunks

# 数据备份
@step_log("backup_chunks")
def backup_chunks(chunks:list[dict[str,Any]],md_path_obj:Path):
    # 1 获取目标地址 md同级 chunk.json
    chunk_json_obj = md_path_obj.parent / "chunk.json"
    chunk_json_obj.write_text(data=json.dumps(chunks,indent=4,ensure_ascii=False),encoding='utf-8')
    logger.info(f"已将chunks备份到{str(chunk_json_obj)}")

def split_document(state: ImportGraphState) -> ImportGraphState:
    """
    文档切分服务：
    1. 按标题层级做一级粗切
    2. 对超长文本做二次细切
    3. 构造 chunks 列表
    4. 回写 chunks
    """
    md_path_obj,md_content,file_title = validate_data_and_content(state)
    chunks = split_document_by_title(md_content,file_title)
    refine_chunks = refine_split_or_merge_chunks(chunks)
    backup_chunks(refine_chunks,md_path_obj)
    state['chunks'] = refine_chunks
    return state


# if __name__ == '__main__':
#     path = Path(r"C:\Users\xuenz\Desktop\AgentLearning\think_tank\output\万用表RS-12的使用\万用表RS-12的使用_new.md")
#     md_content = path.read_text(encoding='utf-8')
#     file_title = "1"
#     chunks = split_document_by_title(md_content,file_title)
#     for i,chunk in enumerate(chunks):
#         print(f"-------------第{i}个chunk")
#         print(chunk['content'])