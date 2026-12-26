#拉取历史消息最大条数
QUERY_HISTORY_LIMIT = 10
# 主体名称确认阈值：高于该分数→ 直接确认[0.75]
ITEM_NAME_CONFIRM_THRESHOLD = 0.65
#主体名称候选阙值：介于两者之间→让用户选择
ITEM_NAME_CANDIDATE_THRESHOLD = 0.50
#给用户选择时，最多展示几个候选
ITEM_NAME_OPTIONS_TOPK = 2
# 混合检索的imit的数量 5
HYBRID_SEARCH_LIMIT_NUMBER = 5
# 混合检索多路的权重
HYBRID_SEARCH_RERANKER_WEIGHTS = (0.5, 0.5)
# 多路融合后，返回几个候选的chunk
RRF_FUSION_TOPK = 5
# RRF平滑系数
RRF_K = 60.0

# 动态截取chunk数 最多10个
RERANK_MAX_TOPK: int = 10
# 最少1个
RERANK_MIN_TOPK: int = 1
# 断崖的百分比
RERANK_GAP_RATIO: float = 0.2
# 断崖分数绝对值
RERANK_GAP_ABS: float = 0.2
# 上下文的有效窗口数量
RERANK_MAX_INPUT_TOKENS: int = 508
# 字符数除以token数
RERANK_SUMMARY_CHAR_RATIO: float = 1.3
# 大模型压缩原文到的最小字符数
RERANK_MIN_SUMMARY_CHARS: int = 50

SUPPORTED_IMAGE_EXTENSIONS =(".jpg", ".jpeg", ".png",".gif", ".bmp", ".webp")

# 三路并行召回节点键名（与 main_graph.py 及 task_utils._NODE_NAME_TO_CN 保持一致）
RECALL_NODE_KEYS = (
    "node_search_embedding",
    "node_search_embedding_hyde",
    "node_web_search_mcp",
)

# 召回为空 / 部分异常 / 全链路故障的统一兜底文案
NO_RESULT_FALLBACK_ANSWER = "抱歉，暂未在本地知识库或联网搜索中检索到与您问题相关的有效资料，请换个问法或稍后重试。"
PARTIAL_FAILURE_NO_RESULT_ANSWER = "抱歉，部分检索服务暂时异常，且其余来源未找到与您问题相关的有效资料，请稍后重试。"
ALL_RECALL_FAILED_ANSWER = "抱歉，当前检索服务暂时不可用，请稍后重试。"