from dataclasses import dataclass, field

from app.shared.config.bailian_mcp_config import McpConfig, mcp_config
from app.shared.config.embedding_config import EmbeddingConfig, embedding_config
from app.shared.config.lm_config import LLMConfig,lm_config
from app.shared.config.milvus_config import MilvusConfig,milvus_config
from app.shared.config.mineru_config import MinerUConfig, mineru_config
from app.shared.config.minio_config import MinIOConfig,minio_config
from app.shared.config.reranker_config import RerankerConfig, reranker_config
from app.shared.config.settings_config import AppSettings, settings


# 体现infra的汇总作用,之前:使用哪个配置文件-> shared/config
# 之后:使用哪个配置 -> infra/config...

@dataclass
class InfraConfig:
    embedding_config:EmbeddingConfig = field(default_factory=lambda :embedding_config)
    lm_config:LLMConfig = field(default_factory=lambda :lm_config)
    mcp_config:McpConfig = field(default_factory=lambda :mcp_config)
    milvus_config:MilvusConfig = field(default_factory=lambda :milvus_config)
    mineru_config:MinerUConfig = field(default_factory=lambda :mineru_config)
    minio_config:MinIOConfig = field(default_factory=lambda :minio_config)
    reranker_config:RerankerConfig = field(default_factory=lambda :reranker_config)
    settings:AppSettings = field(default_factory=lambda :settings)

infra_config = InfraConfig()

print(f"模型的参数:{infra_config.lm_config.base_url}")

"""
实体类/数据类 -> 属性 -> 数据类
    1.TypedDict   langgraph(schema/input/output)  return {}
    2.BaseModel   有初始化方法,参数校验和json转换的方法   使用场景:fastapi
    3.@dataclass  有初始化方法,简化实体类的使用

给引用类型(可变类型)赋默认值时会出现的错误
for field embedding_config is not allowed: use default_factory
@dataclass/basemodel认为变量不安全,一旦一方修改,另一方直接受影响  可以使用深拷贝解决 copy.deepcopy()

"""