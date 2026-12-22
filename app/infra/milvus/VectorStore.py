from pymilvus import AnnSearchRequest

from app.infra.config.providers import infra_config
from app.shared.clients import get_milvus_client, create_hybrid_search_requests, hybrid_search


class MilvusGateway:
    # 3个返回属性的函数


    # 1个返回客户端的函数
    @property
    def chunk_collection_name(self):
        return infra_config.milvus_config.chunks_collection

    @property
    def item_name_collection_name(self):
        return infra_config.milvus_config.item_name_collection

    @property
    def milvus_client(self):
        return get_milvus_client()

    def create_requests(
            self,
            dense_vector,
            sparse_vector,
            *,
            expr=None,
            limit=5
    )-> list[AnnSearchRequest]:
        return create_hybrid_search_requests(dense_vector,sparse_vector,expr=expr,limit=limit)


    def hybrid_search(self,
        *,
        collection_name:str,
        reqs:list[AnnSearchRequest],
        ranker_weights:tuple[float,float]=(0.5, 0.5),
        norm_score:bool=False,
        limit:int = 5,
        output_fields=list[str]|None,
        search_params:dict=None
    )-> list[list[dict]]:
        return hybrid_search(
            client=self.milvus_client,
            collection_name=collection_name,
            reqs=reqs,
            ranker_weights=ranker_weights,
            norm_score=norm_score,
            limit=limit,
            output_fields=output_fields,
            search_params=search_params
        )

milvus_gateway = MilvusGateway()