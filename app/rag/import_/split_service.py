import json
import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.process.import_.agent.state import ImportGraphState
from pathlib import Path

from app.rag.import_.config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_MIN, CHUNK_MAX_SIZE
from app.shared.runtime.logger import logger, step_log


MIN_BODY_CHUNK_SIZE = 100
HTML_ROWSPAN_SAFE_BYTES = 7000

_TITLE_RE = re.compile(r"^#{1,6}\s+.+")
_OPEN_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_MD_TABLE_SEP_RE = re.compile(
    r"^\s*\|?(?:(?:\s*:?-{3,}:?\s*\|)+(?:\s*:?-{3,}:?\s*\|?)|\|\s*:?-{3,}:?\s*\|)\s*$"
)
_HTML_TABLE_TOKEN_RE = re.compile(r"<table\b[^>]*>|</table>", re.IGNORECASE)
_HTML_OPEN_TABLE_RE = re.compile(r"<table\b[^>]*>", re.IGNORECASE)
_HTML_THEAD_RE = re.compile(r"<thead\b[^>]*>.*?</thead>", re.IGNORECASE | re.DOTALL)
_HTML_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_HTML_TH_RE = re.compile(r"<th\b", re.IGNORECASE)
_HTML_ROWSPAN_RE = re.compile(r"\browspan\s*=", re.IGNORECASE)


def _match_open_fence(line: str) -> tuple[str, int] | None:
    match = _OPEN_FENCE_RE.match(line)
    if not match:
        return None
    fence, info = match.group(1), match.group(2)
    fence_char = fence[0]
    # CommonMark：反引号围栏的 info string 中不能包含反引号
    if fence_char == "`" and "`" in info:
        return None
    return fence_char, len(fence)


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    return bool(re.match(rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$", line))


def _strip_title_prefix(content: str, title: str) -> str:
    if title and content.startswith(title + "\n"):
        return content[len(title) + 1:]
    return content


def _flush_text_segment(segments: list[tuple[str, str]], text_lines: list[str]) -> None:
    if not text_lines:
        return
    # 仅去除首尾空行，保留内部缩进和段落间空行
    while text_lines and not text_lines[0].strip():
        text_lines.pop(0)
    while text_lines and not text_lines[-1].strip():
        text_lines.pop()
    if text_lines:
        segments.append(("text", "\n".join(text_lines)))
    text_lines.clear()


def _segment_content(content: str) -> list[tuple[str, str]]:
    """
    将标题正文按顺序切分为 ("text" | "md_table" | "html_table", segment_text)。
    扫描时跳过代码块，防止代码示例中的 | 或 <table> 被误判为表格。
    """
    segments: list[tuple[str, str]] = []
    text_lines: list[str] = []
    lines = content.split("\n")
    i = 0
    fence: tuple[str, int] | None = None

    while i < len(lines):
        line = lines[i]

        # 代码块围栏状态机
        if fence is not None:
            text_lines.append(line)
            if _is_closing_fence(line, fence[0], fence[1]):
                fence = None
            i += 1
            continue

        open_fence = _match_open_fence(line)
        if open_fence is not None:
            fence = open_fence
            text_lines.append(line)
            i += 1
            continue

        # HTML <table> 检测（支持单行、多行及嵌套标签配对）
        open_table_match = _HTML_OPEN_TABLE_RE.search(line)
        if open_table_match is not None:
            prefix = line[:open_table_match.start()]
            if prefix.strip():
                text_lines.append(prefix.rstrip())
            # 从 <table 开始向后按标签深度扫描闭合 </table>
            depth = 0
            found_end = False
            table_start_idx = i
            cursor_line = i
            cursor_col = open_table_match.start()
            table_parts: list[str] = []
            trailing = ""

            while cursor_line < len(lines):
                segment_line = lines[cursor_line]
                search_start = cursor_col
                for token in _HTML_TABLE_TOKEN_RE.finditer(segment_line, search_start):
                    if token.group(0).lower().startswith("</table"):
                        depth -= 1
                        if depth == 0:
                            table_parts.append(segment_line[search_start:token.end()])
                            trailing = segment_line[token.end():]
                            found_end = True
                            break
                    else:
                        depth += 1
                if found_end:
                    break
                table_parts.append(segment_line[search_start:])
                cursor_line += 1
                cursor_col = 0

            if found_end:
                _flush_text_segment(segments, text_lines)
                segments.append(("html_table", "\n".join(table_parts)))
                i = cursor_line + 1
                if trailing.strip():
                    # 同一行 </table> 后还有剩余内容（可能紧跟另一张表），回写处理
                    lines[cursor_line] = trailing
                    i = cursor_line
                continue
            # 未闭合/损坏 HTML：回退按普通文本处理
            text_lines.append(lines[table_start_idx])
            i = table_start_idx + 1
            continue

        # Markdown 管道表格检测：当前行含 | 且下一行为分隔行
        if "|" in line and i + 1 < len(lines) and _MD_TABLE_SEP_RE.match(lines[i + 1]):
            _flush_text_segment(segments, text_lines)
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                table_lines.append(lines[i])
                i += 1
            segments.append(("md_table", "\n".join(table_lines)))
            continue

        text_lines.append(line)
        i += 1

    _flush_text_segment(segments, text_lines)
    return segments


def _split_md_table(table_text: str, max_body_size: int) -> list[str]:
    if len(table_text) <= max_body_size:
        return [table_text]

    lines = table_text.split("\n")
    if len(lines) <= 2:
        return [table_text]

    header_lines = lines[:2]
    header_text = "\n".join(header_lines)
    data_rows = lines[2:]

    pieces: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_text)

    for row in data_rows:
        added_len = 1 + len(row)  # '\n' + row
        if current_rows and current_len + added_len > max_body_size:
            pieces.append("\n".join(header_lines + current_rows))
            current_rows = []
            current_len = len(header_text)

        if not current_rows and len(header_text) + added_len > max_body_size:
            logger.warning(
                f"Markdown表格单行加表头长度({len(header_text) + added_len})超过上限({max_body_size})，按单行独立输出"
            )
            pieces.append("\n".join(header_lines + [row]))
            current_len = len(header_text)
        else:
            current_rows.append(row)
            current_len += added_len

    if current_rows:
        pieces.append("\n".join(header_lines + current_rows))
    return pieces


def _split_html_table(
    table_text: str,
    max_body_size: int,
    splitter: RecursiveCharacterTextSplitter,
) -> list[str]:
    if len(table_text) <= max_body_size:
        return [table_text]

    has_rowspan = bool(_HTML_ROWSPAN_RE.search(table_text))
    table_bytes = len(table_text.encode("utf-8"))
    if has_rowspan and table_bytes <= HTML_ROWSPAN_SAFE_BYTES:
        logger.warning(
            f"检测到含rowspan的HTML表格(length={len(table_text)}, bytes={table_bytes} <= {HTML_ROWSPAN_SAFE_BYTES})，整表保留避免列错位"
        )
        return [table_text]
    if has_rowspan:
        logger.warning(
            f"含rowspan的HTML表格超过安全字节上限({table_bytes} > {HTML_ROWSPAN_SAFE_BYTES})，退回按<tr>分片并保留表头"
        )

    open_match = _HTML_OPEN_TABLE_RE.search(table_text)
    close_idx = table_text.lower().rfind("</table>")
    if open_match is None or close_idx <= open_match.end():
        logger.warning("HTML表格结构不完整，回退普通文本切分")
        return splitter.split_text(table_text)

    open_tag = open_match.group(0)
    close_tag = table_text[close_idx:]
    inner = table_text[open_match.end():close_idx]

    header_html = ""
    thead_match = _HTML_THEAD_RE.search(inner)
    if thead_match is not None:
        header_html = thead_match.group(0)
        body_inner = inner[:thead_match.start()] + inner[thead_match.end():]
        data_rows = [m.group(0) for m in _HTML_TR_RE.finditer(body_inner)]
    else:
        all_rows = [m.group(0) for m in _HTML_TR_RE.finditer(inner)]
        if not all_rows:
            logger.warning("HTML表格未提取到<tr>行，回退普通文本切分")
            return splitter.split_text(table_text)
        if _HTML_TH_RE.search(all_rows[0]):
            header_html = f"<thead>{all_rows[0]}</thead>"
            data_rows = all_rows[1:]
        else:
            data_rows = all_rows

    if not data_rows:
        return [table_text]

    shell_prefix = f"{open_tag}{header_html}<tbody>"
    shell_suffix = f"</tbody>{close_tag}"
    shell_len = len(shell_prefix) + len(shell_suffix)

    pieces: list[str] = []
    current_rows: list[str] = []
    current_len = shell_len

    for row in data_rows:
        if current_rows and current_len + len(row) > max_body_size:
            pieces.append(f"{shell_prefix}{''.join(current_rows)}{shell_suffix}")
            current_rows = []
            current_len = shell_len

        if not current_rows and shell_len + len(row) > max_body_size:
            logger.warning(
                f"HTML表格单行加表头长度({shell_len + len(row)})超过上限({max_body_size})，按单行独立输出"
            )
            pieces.append(f"{shell_prefix}{row}{shell_suffix}")
            current_len = shell_len
        else:
            current_rows.append(row)
            current_len += len(row)

    if current_rows:
        pieces.append(f"{shell_prefix}{''.join(current_rows)}{shell_suffix}")
    return pieces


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
        logger.warning(f"文件名为空,将重新从文件中读取")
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
    chunks: list[dict[str, Any]] = []

    fence: tuple[str, int] | None = None  # 当前打开的代码块围栏 (char, length)
    is_title = False                       # 上一行是否是标题
    current_title: str = ''                # 当前正在处理的标题
    current_lines: list[str] = []          # 当前处理的标题下的内容

    md_content_lines = md_content.split('\n')
    for i, raw_line in enumerate(md_content_lines, start=1):
        # 仅去行尾空白，保留行首缩进（保护代码块与嵌套列表缩进）
        line = raw_line.rstrip()

        # 处于代码块内：原样保留空行与内容，直到同字符且长度>=的围栏闭合
        if fence is not None:
            current_lines.append(line)
            if _is_closing_fence(line, fence[0], fence[1]):
                fence = None
                logger.debug(f"按照标题{current_title}进行文档切片时,离开代码块")
            continue

        # 空行处理：非代码块内压缩连续空行为单个空行，保留 \n\n 段落边界
        if not line:
            if current_lines and current_lines[-1] != "":
                current_lines.append("")
            else:
                logger.debug(f"按照标题{current_title}进行文档切片时,第{i}行为多余空行,跳过")
            continue

        # 进入代码块
        open_fence = _match_open_fence(line)
        if open_fence is not None:
            fence = open_fence
            current_lines.append(line)
            logger.debug(f"按照标题{current_title}进行文档切片时,进入代码块")
            continue

        stripped = line.lstrip()
        # 标题行
        if _TITLE_RE.search(stripped):
            # 1. 判断连续标题
            if is_title:
                n = len(current_title.split('\n'))
                current_title = current_title + '\n' + stripped
                current_lines.insert(n, stripped)
                is_title = True
                logger.debug(f"遇到连续标题,进行标题与当前行内容累加")
                continue

            # 2. 判断孤儿数据 current_title 标题为空,但 current_lines 不为空
            if not current_title and current_lines:
                current_title = stripped
                current_lines.insert(0, stripped)
                is_title = True
                logger.debug(f"遇到孤儿数据,将内容整合进下一标题")
                continue

            # 3. 遇到新的标题 结算
            while current_lines and current_lines[-1] == "":
                current_lines.pop()
            if current_lines:
                chunks.append(
                    {
                        'file_title': file_title,
                        'title': current_title,
                        'content': '\n'.join(current_lines)
                    }
                )

            current_title = stripped
            current_lines = [stripped]
            is_title = True
        else:
            # 普通行（保留原始缩进）
            current_lines.append(line)
            is_title = False

    # 结算最后一个标题的内容
    while current_lines and current_lines[-1] == "":
        current_lines.pop()
    if current_lines:
        chunks.append(
            {
                'file_title': file_title,
                'title': current_title or "default",
                'content': '\n'.join(current_lines)
            }
        )

    return chunks


def _too_long_split(chunk):
    # 1. 数据清洗：仅当 content 确实以 title + '\n' 开头时才剥离前缀（保护无标题 "default" 文档）
    title = chunk.get('title') or ""
    content = chunk.get('content') or ""
    has_title_prefix = bool(title) and content.startswith(title + "\n")
    clean_content = _strip_title_prefix(content, title)
    file_title = chunk.get("file_title")
    sub_content_prefix = (title + '\n') if has_title_prefix else ""

    # 2. 安全预算计算（防止长标题导致 chunk_size <= 0 或 overlap >= chunk_size）
    prefix_len = len(sub_content_prefix)
    raw_text_budget = CHUNK_SIZE - prefix_len
    if raw_text_budget < MIN_BODY_CHUNK_SIZE:
        logger.warning(
            f"标题过长(prefix_len={prefix_len})，正文切分预算由{raw_text_budget}下限保护至{MIN_BODY_CHUNK_SIZE}"
        )
    text_budget = max(MIN_BODY_CHUNK_SIZE, raw_text_budget)
    table_budget = max(text_budget, CHUNK_MAX_SIZE - prefix_len)
    effective_overlap = min(CHUNK_OVERLAP, max(0, text_budget - 1))

    spliter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", "、"],
        chunk_size=text_budget,
        chunk_overlap=effective_overlap,
    )

    # 3. 表格感知分段切分
    pieces: list[str] = []
    for seg_type, seg_text in _segment_content(clean_content):
        if seg_type == "md_table":
            pieces.extend(_split_md_table(seg_text, table_budget))
        elif seg_type == "html_table":
            pieces.extend(_split_html_table(seg_text, table_budget, spliter))
        else:
            trimmed_text = seg_text.strip("\n")
            if trimmed_text.strip():
                pieces.extend(spliter.split_text(trimmed_text))

    sub_chunks: list[dict[str, Any]] = []
    for i, sub_content in enumerate(pieces, start=1):
        sub_chunks.append(
            {
                "file_title": file_title,
                "title": f"{title}_{i}",
                "parent_title": title,
                "part": str(i),
                "content": sub_content_prefix + sub_content,
            }
        )
    logger.info(f"{title}标题对应的内容被切成了{len(sub_chunks)}块")
    return sub_chunks


def _too_short_merge(refine_chunks: list[dict[str, Any]]):
    """
    合并前提: 前指针长度小于 CHUNK_MIN，前后指针是同一个非空 parent_title，以换行符拼接后长度小于 CHUNK_MAX_SIZE。
    """
    logger.info(f"合并前chunk块数量为:{len(refine_chunks)}")
    if not refine_chunks:
        logger.info("合并后chunk块数量为:0")
        return []

    final_chunks: list[dict[str, Any]] = []

    pre_chunk: dict[str, Any] | None = None
    for next_chunk in refine_chunks:
        if pre_chunk is None:
            pre_chunk = next_chunk
            continue

        pre_content = pre_chunk.get('content') or ""
        next_content = next_chunk.get('content') or ""
        pre_parent_title = pre_chunk.get('parent_title', None)
        next_parent_title = next_chunk.get('parent_title', None)
        next_body = _strip_title_prefix(next_content, next_parent_title or "")
        merged_content = f"{pre_content}\n{next_body}" if next_body else pre_content

        if (
            len(pre_content) < CHUNK_MIN
            and pre_parent_title
            and next_parent_title
            and pre_parent_title == next_parent_title
            and len(merged_content) < CHUNK_MAX_SIZE
        ):
            pre_chunk['content'] = merged_content
            pre_chunk['part'] = f"{pre_chunk['part']}+{next_chunk['part']}"
            logger.debug(f"{pre_chunk.get('title')}和{next_chunk.get('title')}可以合并")
        else:
            logger.debug(f"{pre_chunk.get('title')}和{next_chunk.get('title')}不能合并")
            final_chunks.append(pre_chunk)
            pre_chunk = next_chunk

    if pre_chunk is not None:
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
        if len(chunk.get('content') or "") > CHUNK_SIZE:
            refine_chunks.extend(_too_long_split(chunk))
            logger.debug(f"{chunk.get('title')}对应的切块内容大于{CHUNK_SIZE},触发二次切割")
        else:
            refine_chunks.append(chunk)
            logger.debug(f"{chunk.get('title')}对应的切块内容小于等于{CHUNK_SIZE},不触发二次切割")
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