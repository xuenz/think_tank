from app.shared.model import generate_embeddings
from app.shared.model.lm_utils import get_llm_client
from app.infra.config.providers import InfraConfig


class ModelProviders:
    # 获取大语言模型
    def llm_model(self, model_name: str | None = None, json_mode: bool = False):
        return get_llm_client(model=model_name, json_mode=json_mode)

    # 获取视觉模型
    def vision_model(self, model_name: str):
        return get_llm_client(model=model_name)
    # 重排序模型

    # 嵌入模型
    def generate_embeddings(self,texts: list[str]) -> dict[str, list]:
        return generate_embeddings(texts)

model_providers = ModelProviders()


