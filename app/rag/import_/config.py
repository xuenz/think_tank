# MinerU 模型版本配置(vlm = 视觉语言模型)
MINERU_MODEL_VERSION = 'vlm'

# MinerU 任务轮询最大超时时间 (单位: 秒),超过则判定任务失败
MINERU_POLL_TIMEOUT_SECONDS = 600

# mineru 轮询间隔时间,每隔多久查询一次任务状态
MINERU_POLL_INTERVAL_SECONDS = 3

# mineru 文件下载超时时间
MINERU_DOWNLOAD_TIMEOUT_SECONDS = 30

# mineru 普通API请求 / 文件上传超时时间与瞬态重试次数
MINERU_REQUEST_TIMEOUT_SECONDS = 30
MINERU_UPLOAD_TIMEOUT_SECONDS = 120
MINERU_MAX_RETRIES = 2

# 图片的后缀名
SUPPORTED_IMAGE_EXTENSIONS ={".jpg", ".jpeg", ".png",".gif", ".bmp", ".webp"}

# 定义常量输出文件的地址 output
PARSE_PDF_OUTPUT_DIR = 'output'

# md图片提取时的上下文长度
CONTEXT_LENGTH = 100

# 文本切块最大长度: 单个文本块最多包含 1000 字符
CHUNK_MAX_SIZE = 1000  # 能接受最大的长度 长度一定超过chunk_size 更不能容忍小(召回率低)
# 文本切块基准长度: 单个文本块理想大小为 600 字符
CHUNK_SIZE = 600   # 提高准确率
# 文本块重叠长度
CHUNK_OVERLAP = 50
# 最小碎片阈值
CHUNK_MIN = 400    # 提高召回率
# 嵌入向量批处理块大小
CHUNKS_SPLIT_BATCH_SIZE = 5