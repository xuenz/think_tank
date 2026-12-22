from app.shared.model import generate_embeddings, get_reranker_model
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
    def compute_scores(self,pair:list[tuple[str,str]])->list[float]:
        reranker_model= get_reranker_model()
        score_list = reranker_model.compute_score(pair,normalize=True)
        return score_list

    def compute_token_number(self,data:str)->int:
        reranker_model = get_reranker_model()
        tokenizer = reranker_model.tokenizer
        # encode()获得字符串转成token的id 的列表
        # add_special_tokens -> 计算token的时候不要考虑特殊字符(分割字符等等)
        token_id_list = tokenizer.encode(data)
        return len(token_id_list)

    # 嵌入模型
    def generate_embeddings(self,texts: list[str]) -> dict[str, list]:
        return generate_embeddings(texts)


model_providers = ModelProviders()


