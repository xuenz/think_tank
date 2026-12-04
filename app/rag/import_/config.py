# MinerU 模型版本配置(vlm = 视觉语言模型)
MINERU_MODEL_VERSION = 'vlm'

# MinerU 任务轮询最大超时时间 (单位: 秒),超过则判定任务失败
MINERU_POLL_TIMEOUT_SECONDS = 600

# mineru 轮询间隔时间,每隔多久查询一次任务状态
MINERU_POLL_INTERVAL_SECONDS = 3

# mineru 文件下载超时时间
MINERU_DOWNLOAD_TIMEOUT_SECONDS = 30


# 定义常量输出文件的地址 output
PARSE_PDF_OUTPUT_DIR = 'output'