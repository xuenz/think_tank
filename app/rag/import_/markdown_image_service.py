import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from pathlib import Path
from mimetypes import guess_type
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject

from app.rag.import_.config import SUPPORTED_IMAGE_EXTENSIONS, CONTEXT_LENGTH
from app.process.import_.agent.state import ImportGraphState
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger, step_log
from app.infra.model.model_providers import model_providers
from app.infra.minio.ObjectStore import minio_gateway
from app.infra.config.providers import infra_config
from app.shared.utils.rate_limit_utils import apply_api_rate_limit

DEFAULT_VL_MAX_WORKERS = 4
_IMAGE_MIME_FALLBACKS = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}


def _build_image_pattern(image_name: str) -> re.Pattern:
    """构造带路径边界约束的 Markdown 图片匹配正则，避免 1.jpg 误匹配 11.jpg。"""
    return re.compile(
        r"!\[[^\]]*\]\((?:[^()\n]*/)?%s(?=[)\s?#]|$)[^)\n]*\)" % re.escape(image_name)
    )


def _guess_image_mime_type(path: Path | str) -> str:
    mime_type = guess_type(str(path))[0]
    if mime_type:
        return mime_type
    return _IMAGE_MIME_FALLBACKS.get(Path(path).suffix.lower(), "application/octet-stream")


def _sanitize_image_summary(summary: str | None, image_name: str) -> str:
    """清洗 VL 返回的图片摘要，防止 None、换行或方括号破坏 Markdown 图片语法。"""
    text = (summary or "").replace("\r", " ").replace("\n", " ")
    text = text.replace("[", "（").replace("]", "）")
    text = re.sub(r"\s+", " ", text).strip()
    return text or Path(image_name).stem or "产品图片"


@step_log("validate_data_and_paths")
def validate_data_and_paths(state) -> tuple[str,Path,Path]:
    """
    获取参数并校验,返回md_content   md_path_obj images_path_obj
    Args:
        state:

    Returns:md_content md_path_obj images_path_obj
    """
    # 1. 获取md文件的地址
    md_path = state.get('md_path',None)
    # 2. 非空校验
    if not md_path:
        logger.error(f'开始md文件图片增强时发现md_path值为空,业务无法继续')
        raise ValueError(f'开始md文件图片增强时发现md_path值为空,业务无法继续')
    # 3.md_path 转成 Path对象
    md_path_obj = Path(md_path)

    # 4. 文件存在性校验
    if not md_path_obj.is_file():
        logger.error(f'开始md文件图片增强时,{str(md_path_obj)}指向的不是文件,业务无法继续')
        raise FileNotFoundError(f'开始md文件图片增强时,{str(md_path_obj)}指向的不是文件,业务无法继续')

    # 5. 基于 md_path_obj 读取文件内容
    md_content = md_path_obj.read_text(encoding='utf-8')

    # 6.防止没有图片,直接跳过这一步
    state['md_content'] = md_content

    # 7. 拼接图片文件夹
    images_path_obj = md_path_obj.parent / "images"

    return md_content,md_path_obj,images_path_obj



@step_log("extract_image_context_info")
def extract_image_context_info(md_content:str,images_list:list[Path])-> list[tuple[str,Path,tuple[str,str]]]:
    """
    从md文件中提取图片目录下的每张图片的上下文
    Args:
        md_content: md文件的内容
        images_list: 图片文件夹下的图片path对象列表

    Returns:[(图片名,图片的完整地址,(上文,下文)),(),()...]

    """
    # ![](images/c24fa56173b7464bbb5a8979f5e280e.jpg)
    md_length = len(md_content)
    images_context_list = []

    for image_path_obj in images_list:
        image_name = str(image_path_obj.name)
        # 带路径边界的正则匹配查找，避免 1.jpg 误匹配 11.jpg
        image_match: re.Match | None = _build_image_pattern(image_name).search(md_content)
        # 判断是否匹配到
        if not image_match:
            logger.debug(f"按照图片名{image_name}在md文件中匹配上下文时,图片未匹配到,跳过")
            continue

        start, end = image_match.span()
        up_context = md_content[max(start - CONTEXT_LENGTH, 0):start]
        down_context = md_content[end:min(end + CONTEXT_LENGTH, md_length)]

        images_context_list.append((image_name, image_path_obj, (up_context, down_context)))
    if images_context_list:
        logger.info(f"图片匹配上下文完成,一共匹配了{len(images_context_list)}张图片,参考示例:{images_context_list[0]}")
    else:
        logger.info("图片匹配上下文完成,共匹配到0张图片(images目录中的图片均未在md文件中被引用)")
    return images_context_list


def _summarize_single_image(
    image_info: tuple[str, Path, tuple[str, str]],
    md_name: str,
    chain,
) -> tuple[str, str | None]:
    image_name, image_path_obj, context = image_info
    try:
        # 访问限制（线程安全）
        apply_api_rate_limit(max_requests=3000, window_seconds=60)
        prompt_text = load_prompt('image_summary', root_folder=md_name, image_content=context)
        image_data = image_path_obj.read_bytes()
        base64_image_str = base64.b64encode(image_data).decode(encoding='utf-8')
        mime_type = _guess_image_mime_type(image_path_obj)
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": prompt_text
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{base64_image_str}"
                    }
                }
            ]
        )
        summary = chain.invoke(input=[message])
        cleaned_summary = _sanitize_image_summary(summary, image_name)
        logger.debug(f"本次识别的图片名:{image_name},识别的语义为:{cleaned_summary}")
        return image_name, cleaned_summary
    except Exception as e:
        logger.warning(f"调用视觉模型总结图片{image_name}失败,后续将降级为默认描述: {e}")
        return image_name, None


@step_log("call_vision_summary_images")
def call_vision_summary_images(
    images_context_list: list[tuple[str, Path, tuple[str, str]]],
    md_name: str,
    max_workers: int = DEFAULT_VL_MAX_WORKERS,
) -> dict[str, str]:
    """
    将每张图片和其上下文并发传入视觉模型获取语义总结（单图失败不影响其余图片）
    """
    if not images_context_list:
        logger.info("图片上下文列表为空,跳过视觉模型总结")
        return {}

    images_summary_dict: dict[str, str] = {}
    vision_model = model_providers.vision_model(model_name=infra_config.lm_config.lv_model)
    chain = vision_model | StrOutputParser()

    worker_count = max(1, min(max_workers, len(images_context_list)))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(_summarize_single_image, image_info, md_name, chain)
            for image_info in images_context_list
        ]
        for future in as_completed(futures):
            image_name, summary = future.result()
            if summary:
                images_summary_dict[image_name] = summary

    if images_summary_dict:
        sample_key, sample_val = next(iter(images_summary_dict.items()))
        logger.info(
            f"图片总结信息结束,一共成功提取了{len(images_summary_dict)}/{len(images_context_list)}张图片,"
            f"参考数据为:{sample_key} -> {sample_val}"
        )
    else:
        logger.warning(
            f"图片总结信息结束,0/{len(images_context_list)}张图片成功提取语义,后续将使用默认图片描述"
        )
    return images_summary_dict


@step_log("upload_to_minio")
def upload_to_minio(images_context_list: list[tuple[str, Path, tuple[str, str]]], md_stem: str) -> dict[str, str]:
    """
    向 MinIO 上传图片（统一使用无前导 '/' 的对象键名，先覆盖上传新图，全部成功后再清理陈旧旧图）
    """
    if not images_context_list:
        return {}

    try:
        minio_client = minio_gateway.minio
    except Exception as e:
        logger.error(f"初始化MinIO客户端失败,跳过图片上传与视觉模型调用: {e}")
        return {}

    if minio_client is None:
        logger.error("MinIO客户端为None,跳过图片上传与视觉模型调用")
        return {}

    bucket_name = minio_gateway.bucket_name
    images_prefix = (minio_gateway.images_prefix or "").strip("/")
    clean_stem = md_stem.strip("/")
    md_images_dir = f"{images_prefix}/{clean_stem}/" if images_prefix else f"{clean_stem}/"

    images_url_dict: dict[str, str] = {}
    uploaded_keys: set[str] = set()
    failed_uploads: list[str] = []

    for image_info in images_context_list:
        image_name = image_info[0]
        image_path_obj = image_info[1]
        object_name = f"{md_images_dir}{image_name}"
        image_url = minio_gateway.build_image_url(object_name)

        try:
            minio_client.fput_object(
                bucket_name=bucket_name,
                object_name=object_name,
                file_path=str(image_path_obj.resolve()),
                content_type=_guess_image_mime_type(image_path_obj)
            )
            images_url_dict[image_name] = image_url
            uploaded_keys.add(object_name)
            logger.debug(f"上传{image_name}图片成功,将其url:{image_url}添加到结果中")
        except Exception as e:
            failed_uploads.append(image_name)
            logger.warning(f"向minio上传图片{image_name}时出现异常,异常信息为:{e},将跳过这张图片")

    # 仅当本次所有图片均上传成功时，再清理该前缀下不在本次上传集合中的旧对象，避免中途失败丢图
    if uploaded_keys and not failed_uploads:
        try:
            objects = minio_client.list_objects(bucket_name, prefix=md_images_dir, recursive=True)
            stale_objects = [
                DeleteObject(obj.object_name)
                for obj in objects
                if obj.object_name not in uploaded_keys
            ]
            if stale_objects:
                logger.warning(
                    f"清理minio目录{md_images_dir}下的陈旧图片,数量为:{len(stale_objects)}"
                )
                errors = minio_client.remove_objects(bucket_name, stale_objects)
                for error in errors:
                    logger.warning(f"陈旧图片删除时出现异常:{error}")
        except Exception as e:
            logger.warning(f"清理minio目录{md_images_dir}陈旧图片失败(不影响本次已上传图片): {e}")
    elif failed_uploads:
        logger.warning(
            f"本次存在上传失败的图片{failed_uploads},暂不清理目录{md_images_dir}中的旧对象以避免丢图"
        )

    logger.info(f"上传图片文件完成,共上传了{len(images_url_dict)}/{len(images_context_list)}张图片")
    return images_url_dict


@step_log("replace_old_md_content")
def replace_old_md_content(md_content, images_summary_dict, images_url_dict) -> str:
    """
    替换原文中的图片内容
    """
    for image_name, image_url in images_url_dict.items():
        image_summary = _sanitize_image_summary(images_summary_dict.get(image_name), image_name)
        rec = _build_image_pattern(image_name)
        md_content = rec.sub(lambda _, s=image_summary, u=image_url: f"![{s}]({u})", md_content)

    logger.info("md文件中图片内容替换完成")
    return md_content

def backup_new_md_content(new_md_content,md_path_obj)->Path:
    new_md_path_obj = md_path_obj.with_name(f"{md_path_obj.stem}_new.md")
    new_md_path_obj.write_text(data=new_md_content,encoding='utf-8')
    return new_md_path_obj


@step_log("enrich_markdown_images")
def enrich_markdown_images(state: ImportGraphState) -> ImportGraphState:
    """
    Markdown 图片增强服务：
    1. 扫描 Markdown 中的图片
    2. 调用多模态模型生成图片说明
    3. 上传图片到 MinIO
    4. 替换 Markdown 图片地址并回写 md_content
    """
    # 1. 获取校验后的md文件内容,md文件地址,图片文件地址
    md_content, md_path_obj, images_path_obj = validate_data_and_paths(state)
    # 2. 图片文件地址校验
    if not images_path_obj.is_dir():
        logger.info(f'开始md文件图片增强时发现图片文件夹{str(images_path_obj)}不存在,跳过该节点')
        return state

    # 3. 将照片文件夹中的图片提取出来,并判断是否有图片（兼容大小写并排除子目录）
    files_list = list(images_path_obj.iterdir())
    images_list = []
    for file in files_list:
        if file.is_file() and file.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            images_list.append(file)
        else:
            logger.debug(f"文件对象{file}不是受支持的图片文件,跳过进行下一次处理")
    if not images_list:
        logger.warning(f'开始md文件图片增强时发现图片文件夹{str(images_path_obj)}中不存在图片,跳过该节点')
        return state

    images_context_list = extract_image_context_info(md_content, images_list)

    if not images_context_list:
        logger.info(f"{md_path_obj}: images目录中的图片均未在md文件中被引用,无需图片处理,直接跳转到下一个节点!")
        return state

    # 先上传图片到 MinIO，仅对上传成功的图片调用视觉模型，避免上传失败浪费 Token
    images_url_dict = upload_to_minio(images_context_list, md_path_obj.stem)
    if not images_url_dict:
        logger.warning(f"{md_path_obj}: 没有图片成功上传至MinIO,跳过视觉模型总结与链接替换")
        return state

    uploaded_context_list = [info for info in images_context_list if info[0] in images_url_dict]
    images_summary_dict = call_vision_summary_images(uploaded_context_list, md_path_obj.stem)

    new_md_content = replace_old_md_content(md_content, images_summary_dict, images_url_dict)

    new_md_path_obj = backup_new_md_content(new_md_content, md_path_obj)

    state['md_content'] = new_md_content
    state['md_path'] = str(new_md_path_obj)

    return state
