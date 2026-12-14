import re
from pathlib import Path
from mimetypes import guess_type
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject, DeleteError

from app.rag.import_.config import SUPPORTED_IMAGE_EXTENSIONS,CONTEXT_LENGTH
from app.process.import_.agent.state import ImportGraphState
from app.shared.runtime.load_prompt import load_prompt
from app.shared.runtime.logger import logger, step_log
from app.infra.model.model_providers import model_providers
from app.infra.minio.ObjectStore import minio_gateway
from app.infra.config.providers import infra_config
import base64

from app.shared.utils.rate_limit_utils import apply_api_rate_limit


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
        # 正则匹配查找
        image_match:re.Match|None = re.search(r"\!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)",md_content)
        # 判断是否匹配到
        if not image_match:
            logger.debug(f"按照图片名{image_name}在md文件中匹配上下文时,图片未匹配到,跳过")
            continue

        start,end = image_match.span()
        up_context = md_content[max(start-CONTEXT_LENGTH,0):start]
        down_context = md_content[end:min(end+101,md_length)]

        images_context_list.append((image_name,image_path_obj,(up_context,down_context)))
    logger.info(f"图片匹配上下文完成,一共匹配了{len(images_context_list)}张图片,{"参考示例:"+str(images_context_list[0]) if len(images_context_list)>=0 else 'images文件夹都是非图片文件'}")
    return images_context_list

@step_log("call_vision_summary_images")
def call_vision_summary_images(images_context_list:list[tuple[str,Path,tuple[str,str]]],md_name:str) -> dict[str,str]:
    """
    将每张图片和其上下文 传入 视觉模型 获取语义总结
    Args:
        images_context_list:
        md_name:

    Returns: 一个字典,key为图片名,value为图片总结

    """

    images_summary_dict = {}
    vision_model = model_providers.vision_model(model_name=infra_config.lm_config.lv_model)
    chain = vision_model | StrOutputParser()

    for image_info in images_context_list:

        # 访问限制 不能超过模型每分钟数量 3000
        apply_api_rate_limit(max_requests=3000,window_seconds=60)


        image_name = image_info[0]

        # 构造每张图片的提示词
        context = image_info[2]
        prompt_text = load_prompt('image_summary',root_folder=md_name,image_content=context)

        # 读取每张图片的数据
        image_path_obj = image_info[1]
        image_data = image_path_obj.read_bytes()
        base64_image_str = base64.b64encode(image_data).decode(encoding='utf-8')
        mime_type = guess_type(image_path_obj)[0]

        # 构造传给模型的message
        message = HumanMessage(
            content=[
                {
                    "type":"text",
                    "text":prompt_text
                },
                {
                    "type":"image_url",
                    "image_url":{
                        "url":f"data:{mime_type};base64,{base64_image_str}"
                    }
                }
            ]
        )

        summary = chain.invoke(input=[message])
        images_summary_dict[image_name] = summary
        logger.debug(f"本次识别的图片名:{image_name},识别的语义为:{summary}")

    logger.info(f"图片总结信息结束,一共提取了{len(images_summary_dict)}张图片,参考数据为:{next(iter(images_summary_dict))}")
    return images_summary_dict

@step_log("upload_to_minio")
def upload_to_minio(images_context_list:list[tuple[str,Path,tuple[str,str]]],md_stem:str) -> dict[str,str]:
    """
    向minio上传图片
    Args:
        images_context_list:
        md_stem:

    Returns: 图片名与图片直链对应的字典

    """
    # 创建一个minio客户端
    minio_client = minio_gateway.minio

    bucket_name = minio_gateway.bucket_name
    images_prefix = minio_gateway.images_prefix
    md_images_dir = f"{images_prefix[1:]}/{md_stem}/"  # 文件夹前不能有/


    # 根据固定的前缀查询 该文件是否已上传图片,若已上传先清空文件夹
    objects = minio_client.list_objects(bucket_name,md_images_dir,True)
    # objects为生成器,即使没有元素,也不为空
    delete_objects_list:list[DeleteObject] = [DeleteObject(obj.object_name) for obj in objects]
    if delete_objects_list:
        logger.warning(f"向minio上传文件夹时,该文件对应的文件夹{md_images_dir}不为空,数量为:{len(delete_objects_list)},将删除该文件夹中的文件后继续上传")
        errors = minio_client.remove_objects(bucket_name,delete_objects_list)
        for error in errors:
            logger.debug(f"图片删除时出现异常:{error}")


    images_url_dict = {}
    # 上传每张图片
    # [(图片名, 图片的完整地址, (上文, 下文)), (), ()...]
    # object_name: /upload-images/文件名/图片名.jpg,必须以/开头
    for image_info in images_context_list:
        # 获取图片文件名,拼接object_name
        image_name = image_info[0]
        object_name = images_prefix +'/'+ md_stem + '/' + image_name

        # 获取图片地址
        image_path_obj = image_info[1]

        image_url = minio_gateway.build_image_url(object_name)

        try:
            # 向minio中上传文件
            minio_client.fput_object(
                bucket_name=bucket_name,
                object_name=object_name,
                file_path=str(image_path_obj.resolve()),
                content_type=guess_type(image_name)[0]
            )
            images_url_dict[image_name] = image_url
            logger.debug(f"上传{image_name}图片成功,将其url:{image_url}添加到结果中")
        except Exception as e:
            logger.warning(f"向minio上传图片{image_name}时出现异常,异常信息为:{e},将跳过这张图片")
            continue

    logger.info(f"上传图片文件完成,共上传了{len(images_url_dict)}张图片")
    return images_url_dict

@step_log("replace_old_md_content")
def replace_old_md_content(md_content,images_summary_dict,images_url_dict)->str:
    """
    替换原文中的图片内容
    Args:
        md_content:
        images_summary_dict:
        images_url_dict:

    Returns:
        修改后的md_content
    """
    for image_name,image_url in images_url_dict.items():
        image_summary = images_summary_dict.get(image_name)

        # 正则匹配
        rec = re.compile(r"\!\[.*?\]\(.*?"+re.escape(image_name)+r".*?\)")
        # 正则替换
        f"""
            sub()
            参数1: 如果有  \数字  代表分组替换, 可以传入一个匿名函数 lambada _: ![{image_summary}]({image_url})
            返回一个替换后的字符串,原始字符串不动
        """
        md_content = rec.sub(lambda _: f"![{image_summary}]({image_url})",md_content) #

    logger.info(f"md文件中图片内容替换完成")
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

    # 3. 将照片文件夹的中的图片提取 出来,并判断是否有图片
    files_list = list(images_path_obj.iterdir())
    images_list = []
    for file in files_list:
        if file.suffix in SUPPORTED_IMAGE_EXTENSIONS:
            images_list.append(file)
        else:
            logger.debug(f"文件对象{file}不是一张图片,跳过进行下一次处理")
    if not images_list:
        logger.warning(f'开始md文件图片增强时发现图片文件夹{str(images_path_obj)}中不存在图片,跳过该节点')
        return state


    images_context_list = extract_image_context_info(md_content,images_list)

    if not images_context_list:
        # 为空，或者图片
        logger.info(f"{md_path_obj}:md文件，images文件夹不为空，但是没有图片，无需图片处理，直接跳转到下一个节点!")
        return state

    images_summary_dict = call_vision_summary_images(images_context_list,md_path_obj.stem)

    images_url_dict = upload_to_minio(images_context_list,md_path_obj.stem)

    new_md_content = replace_old_md_content(md_content, images_summary_dict, images_url_dict)

    new_md_path_obj = backup_new_md_content(new_md_content,md_path_obj)

    state['md_content'] = new_md_content
    state['md_path'] = str(new_md_path_obj)

    return state
