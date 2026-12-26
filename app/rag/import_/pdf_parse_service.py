import re
from shutil import unpack_archive, rmtree
import time
from pathlib import Path

import requests

from app.rag.import_.config import (
    MINERU_DOWNLOAD_TIMEOUT_SECONDS,
    MINERU_MAX_RETRIES,
    MINERU_MODEL_VERSION,
    MINERU_POLL_INTERVAL_SECONDS,
    MINERU_POLL_TIMEOUT_SECONDS,
    MINERU_REQUEST_TIMEOUT_SECONDS,
    MINERU_UPLOAD_TIMEOUT_SECONDS,
    PARSE_PDF_OUTPUT_DIR,
)
from app.shared.runtime.logger import logger, PROJECT_ROOT, step_log
from app.infra.config.providers import infra_config
from app.process.import_.agent.state import ImportGraphState


def _request_with_retry(func, *, op_name: str, max_retries: int = MINERU_MAX_RETRIES, base_delay: float = 1.0):
    """对瞬态网络异常及 5xx 响应做有限次指数退避重试，4xx 直接失败。"""
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = func()
            if 500 <= response.status_code < 600 and attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                logger.warning(f"{op_name} 返回 {response.status_code}，第 {attempt + 1}/{max_retries} 次重试（{delay:.1f}s 后）")
                time.sleep(delay)
                continue
            return response
        except requests.RequestException as e:
            last_error = e
            if attempt >= max_retries:
                break
            delay = base_delay * (2 ** attempt)
            logger.warning(f"{op_name} 网络异常({e})，第 {attempt + 1}/{max_retries} 次重试（{delay:.1f}s 后）")
            time.sleep(delay)
    raise RuntimeError(f"{op_name} 在重试 {max_retries} 次后仍失败: {last_error}") from last_error


@step_log("validate_data_and_paths")
def validate_data_and_paths(state: ImportGraphState) -> tuple[Path, Path]:
    pdf_path = state.get('pdf_path')
    local_dir = state.get('local_dir')
    # 非空校验
    if not pdf_path:
        logger.error(f"pdf地址为空,业务无法继续!")
        raise ValueError(f"pdf地址为空,业务无法继续!")
    if not local_dir:
        local_dir = PROJECT_ROOT / PARSE_PDF_OUTPUT_DIR
        logger.warning(f"pdf输出地址为空,赋为默认值{local_dir}")
    # 将字符地址 转换为 Path对象
    pdf_path_obj: Path = Path(pdf_path)
    local_dir_obj: Path = Path(local_dir)
    # 存在性校验
    if not pdf_path_obj.is_file():
        logger.error(f"pdf地址为{str(pdf_path_obj)},但未找到文件,业务无法继续!")
        raise FileNotFoundError(f"pdf地址为{str(pdf_path_obj)},但未找到文件,业务无法继续!")
    if not local_dir_obj.is_dir():
        local_dir_obj.mkdir(parents=True, exist_ok=True)
        logger.warning(f"pdf输出目录不存在,自动创建完成")

    return pdf_path_obj, local_dir_obj


@step_log("upload_pdf_and_poll")
def upload_pdf_and_poll(pdf_path_obj) -> str:
    token = infra_config.mineru_config.api_key
    url = f"{infra_config.mineru_config.base_url}/file-urls/batch"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    # 请求体
    payload = {
        "files": [
            {"name": pdf_path_obj.name}
        ],
        "model_version": MINERU_MODEL_VERSION
    }
    # 请求 文件上传地址（带超时与瞬态重试）
    response = _request_with_retry(
        lambda: requests.post(url=url, headers=headers, json=payload, timeout=MINERU_REQUEST_TIMEOUT_SECONDS),
        op_name="MinerU申请上传地址",
    )

    # 网络状态码检查
    status_code = response.status_code
    if status_code != 200:
        logger.error(f"向MinerU请求文件上传地址时失败,网络状态错误{status_code}")
        raise RuntimeError(f"向MinerU请求文件上传地址时失败,网络状态错误{status_code}")

    json_dict = response.json()
    # 业务状态码检查
    code = json_dict.get('code', -1)
    if code != 0:
        logger.error(f"向MinerU请求文件上传地址时失败,业务状态错误:{code}")
        raise RuntimeError(f"向MinerU请求文件上传地址时失败,业务状态错误:{code}")

    data_dict = json_dict.get('data') or {}
    batch_id = data_dict.get('batch_id')
    if not batch_id:
        logger.error(f"向MinerU请求文件上传地址返回的响应体中batch_id不存在")
        raise RuntimeError(f"向MinerU请求文件上传地址返回的响应体中batch_id不存在")
    file_urls = data_dict.get('file_urls') or []
    if not file_urls or not file_urls[0]:
        logger.error(f"向MinerU请求文件上传地址返回的响应体中file_url不存在")
        raise RuntimeError(f"向MinerU请求文件上传地址返回的响应体中file_url不存在")
    file_url = file_urls[0]
    # 向指定服务器上传文件（带超时与瞬态重试）
    with requests.Session() as session:
        data = pdf_path_obj.read_bytes()
        session.trust_env = False
        upload_response = _request_with_retry(
            lambda: session.put(url=file_url, data=data, timeout=MINERU_UPLOAD_TIMEOUT_SECONDS),
            op_name="MinerU上传PDF文件",
        )
        if upload_response.status_code != 200:
            logger.error(f'上传文件失败,返回状态码为{upload_response.status_code}')
            raise RuntimeError(f'上传文件失败,返回状态码为{upload_response.status_code}')

    logger.info(f'成功上传文件到MinerU的文件服务器中')

    # 使用batch_id 轮询获取解析结果,提取zip_url
    url = f"{infra_config.mineru_config.base_url}/extract-results/batch/{batch_id}"
    interval_time = MINERU_POLL_INTERVAL_SECONDS
    timeout_time = MINERU_POLL_TIMEOUT_SECONDS
    start_time = time.time()
    consecutive_errors = 0

    while True:
        # 3.1 有没有超出等待时间
        if time.time() - start_time > timeout_time:
            logger.error(f'轮询获取解析结果超时,提前终止')
            raise TimeoutError(f'轮询获取解析结果超时,提前终止')
        # 3.2 判断 申请状态请求（带超时与瞬态网络错误容忍）
        try:
            poll_response = requests.get(url=url, headers=headers, timeout=MINERU_REQUEST_TIMEOUT_SECONDS)
            consecutive_errors = 0
        except requests.RequestException as e:
            consecutive_errors += 1
            if consecutive_errors > MINERU_MAX_RETRIES:
                logger.error(f"轮询获取解析结果连续网络异常({consecutive_errors}次),提前终止: {e}")
                raise RuntimeError(f"轮询获取解析结果连续网络异常: {e}") from e
            logger.warning(f"轮询获取解析结果网络抖动({consecutive_errors}/{MINERU_MAX_RETRIES}): {e}")
            time.sleep(interval_time)
            continue
        # 3.3 判断 网络状态码
        if poll_response.status_code != 200:
            if 500 <= poll_response.status_code < 600:
                logger.warning(f"轮询获取解析结果,状态码为{poll_response.status_code}")
                time.sleep(interval_time)
                continue
            else:
                logger.error(f"轮询获取解析结果,状态码为{poll_response.status_code},业务无法继续,提前终止")
                raise RuntimeError(f"轮询获取解析结果,状态码为{poll_response.status_code},业务无法继续,提前终止")
        # 3.4 判断 业务状态码
        poll_response_dict = poll_response.json()
        poll_code = poll_response_dict.get('code', -1)
        if poll_code != 0:
            logger.error(f"轮询获取解析结果,业务状态错误:{poll_code}")
            raise RuntimeError(f"轮询获取解析结果,业务状态错误:{poll_code}")

        extract_results = (poll_response_dict.get('data') or {}).get('extract_result') or []
        if not extract_results or not isinstance(extract_results[0], dict):
            logger.error("轮询获取解析结果响应体中extract_result为空或格式异常")
            raise RuntimeError("轮询获取解析结果响应体中extract_result为空或格式异常")
        poll_result_dict = extract_results[0]
        poll_state = poll_result_dict.get('state')
        if poll_state == 'done':
            zip_url = poll_result_dict.get('full_zip_url')
            if not zip_url:
                logger.error("MinerU返回解析完成,但full_zip_url为空")
                raise RuntimeError("MinerU返回解析完成,但full_zip_url为空")
            logger.info(f'成功获取pdf解析后的zip文件url地址:{zip_url}')
            return zip_url
        elif poll_state == 'failed':
            logger.info(f'向minerU获取文件解析结果,解析失败,提前终止')
            raise RuntimeError(f'向minerU获取文件解析结果,解析失败,提前终止')
        else:
            logger.info(f'向minerU获取文件解析结果,解析状态:{poll_state},正在解析中')
            time.sleep(interval_time)
            continue


@step_log("download_zip_and_extract_md")
def download_zip_and_extract_md(zip_url: str, local_dir_obj: Path, file_name: str) -> Path:
    # 下载zip（带超时与瞬态重试）
    response = _request_with_retry(
        lambda: requests.get(url=zip_url, timeout=MINERU_DOWNLOAD_TIMEOUT_SECONDS),
        op_name="MinerU下载解析结果ZIP",
    )

    # 判断网络状态码
    if response.status_code != 200:
        logger.error(f"向MinerU返回的文件下载地址{zip_url}请求出现网络状态错误:{response.status_code},提前终止")
        raise RuntimeError(f"向MinerU返回的文件下载地址{zip_url}请求出现网络状态错误:{response.status_code},提前终止")

    # 将响应体中的数据写入到本地文件
    zip_file_obj = local_dir_obj / f"{file_name}.zip"
    zip_file_obj.write_bytes(data=response.content)

    # 创建解压目录
    extract_dir = local_dir_obj / file_name
    # 先清空解压文件夹
    if extract_dir.is_dir():
        rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    # 解压下载的压缩文件
    unpack_archive(filename=zip_file_obj, extract_dir=extract_dir)

    # 查找对应的md文件
    md_file_list = list(extract_dir.rglob("*.md"))
    # 若文件列表为空则抛出异常
    if not md_file_list:
        logger.error(f"MinerU返回的文件下载成功,但解压zip文件后的文件夹中不存在md文件,解压路径为{extract_dir}")
        raise FileNotFoundError(
            f"MinerU返回的文件下载成功,但解压zip文件后的文件夹中不存在md文件,解压路径为{extract_dir}")
    # 给解压缩后的md文件重命名
    for md_file in md_file_list:
        if md_file.stem == 'full':
            md_file_obj = md_file.rename(md_file.with_name(f"{file_name}.md"))
            logger.info(f"MinerU返回的文件下载并解压成功,文件路径为{str(md_file_obj)}")
            return md_file_obj
        elif md_file.stem == file_name:
            logger.info(f"MinerU返回的文件下载并解压成功,文件路径为{str(md_file)}")
            return md_file

    logger.error(
        f"向minerU返回的下载文件地址:{zip_url}请求，文件下载成功，解压后文件名不叫full或者文件名，请根据官网明确后，再解析!")
    raise FileNotFoundError(
        f"向minerU返回的下载文件地址:{zip_url}请求，文件下载成功，解压后文件名不叫full或者文件名，请根据官网明确后，再解析!")


@step_log("parse_pdf_to_markdown")
def parse_pdf_to_markdown(state: ImportGraphState) -> ImportGraphState:
    """
    PDF 解析服务：
    1. 调用 MinerU
    2. 下载并解压解析结果
    3. 获取 Markdown 路径和正文内容
    4. 回写 md_path / md_content / local_dir
    """
    pdf_path_obj, local_dir_obj = validate_data_and_paths(state)
    zip_url = upload_pdf_and_poll(pdf_path_obj)
    md_file_obj = download_zip_and_extract_md(zip_url, local_dir_obj, pdf_path_obj.stem)
    state['md_path'] = str(md_file_obj)
    state['md_content'] = md_file_obj.read_text(encoding='utf-8')
    return state
