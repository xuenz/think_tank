"""
封装minio的公共模块类,方便统一调用
"""
from sys import prefix
from app.shared.runtime.logger import logger
from modelscope.fileio import file

from app.infra.config.providers import infra_config
from app.shared.clients.minio_utils import get_minio_client
class MinioGateway:

    # 返回桶名
    @property
    def bucket_name(self):
        return infra_config.minio_config.bucket_name
    # 图片的公共前缀
    @property
    def images_prefix(self):
        return infra_config.minio_config.minio_img_dir
    # 返回client对象
    @property
    def minio(self):
        return get_minio_client()
    # 拼接访问地址
    def build_image_url(self,object_name:str)->str:
        """
        拼接访问地址
        Args:
            object_name: /upload-images/文件名/图片名.jpg,必须以/开头

        Returns:

        """
        minio_config = infra_config.minio_config
        # http / https :// + 端点 + 桶名 + 对象名
        prefix = 'https://' if minio_config.minio_secure else 'http://'
        endpoint = minio_config.endpoint
        bucket_name = minio_config.bucket_name
        image_url = f"{prefix}{endpoint}/{bucket_name}{object_name}"
        logger.info(f"为:{object_name}拼接minio的访问地址为:{image_url}")
        return image_url

minio_gateway = MinioGateway()