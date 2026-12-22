import sys

from app.shared.runtime.logger import node_log
from app.rag.query.rerank_service import rerank_documents
from app.shared.utils.task_utils import add_done_task, add_running_task

@node_log("node_rerank")
def node_rerank(state):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    state = rerank_documents(state)
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return state

if __name__ == "__main__":
    mock_rrf_chunks = [
        {"chunk_id": "local_1", "content": "RRF是一种倒数排名融合算法", "title": "算法介绍"},
        {"chunk_id": "local_2", "content": "BGE是一个强大的重排序模型", "title": "模型介绍"},
    ]
    mock_web_docs = [
        {"title": "Rerank技术详解1", "url": "http://web.com/1", "content": "Rerank即重排序，常用于RAG系统的第二阶段"},
        {"title": "Rerank技术详解2", "url": "http://web.com/1", "content": " Rerank（重排序）是对初步检索结果进行精细排序的技术，用于提升检索结果的相关性和大语言模型生成答案的准确性。 Rerank的基本概念 在RAG（检索增强生成）系统中，初步检索通常通过向量检索或关键词匹配快速获取候选文档，但这种排序仅基于表面相似度，容易将不相关或低质量文档排在前面。Rerank的作用就是对这些候选文档进行二次排序，将最相关、最有用的文档排在前面，从而为LLM提供高质量上下文，提高生成答案的准确度和效率 掘金 掘金 +1 。 简单比喻：就像在图书馆快速抓了一堆书，Rerank帮助你从中挑出最有用的几本，使查资料更快更准 掘金 掘金 。 Rerank的作用 克服初步检索局限：向量检索只看向量距离，忽略文本深层语义和逻辑，Rerank可以纠正这些偏差 掘金 掘金 。 剔除无关信息：减少对LLM生成答案的干扰，提高输出质量 掘金 掘金 +1 。 优化排序策略：通过语义相关性或其他评分机制，使最相关的文档优先被使用 知乎 知乎 +1 。 常用Rerank方法与模型 Cohere Rerank：商业闭源模型，根据查询语义对文本进行排序，常与LangChain或LlamaIndex集成使用 知乎 知乎 +1 。 开源模型：如bge-rerank-base、bge-rerank-large，可部署在本地服务中，通过API接口进行Rerank操作 知乎 知乎 +1 。 RRF算法：基础的重排序算法，通过对文档列表进行加权排序实现 CSDN CSDN 。 实现方式 在LangChain中：Rerank通常作为DocumentCompressor或ContextualCompressionRetriever组件使用，可单独调用或与检索器结合，实现二次排序 CSDN CSDN +1 。 在向量数据库中：如Weaviate，可在检索结果返回后调用Rerank模型进行排序，提升相关性 CSDN CSDN +1 。 本地部署：使用TEI（Text Embedding Inherence）工具部署Rerank模型，通过FastAPI接口提供服务，实现自定义Rerank逻辑 知乎 知乎 。"},
        {"title": "Rerank技术详解3", "url": "http://web.com/1", "content": " Rerank（重排序）是对初步检索结果进行精细排序的技术，用于提升检索结果的相关性和大语言模型生成答案的准确性。 Rerank的基本概念 在RAG（检索增强生成）系统中，初步检索通常通过向量检索或关键词匹配快速获取候选文档，但这种排序仅基于表面相似度，容易将不相关或低质量文档排在前面。Rerank的作用就是对这些候选文档进行二次排序，将最相关、最有用的文档排在前面，从而为LLM提供高质量上下文，提高生成答案的准确度和效率 掘金 掘金 +1 。 简单比喻：就像在图书馆快速抓了一堆书，Rerank帮助你从中挑出最有用的几本，使查资料更快更准 掘金 掘金 。 Rerank的作用 克服初步检索局限：向量检索只看向量距离，忽略文本深层语义和逻辑，Rerank可以纠正这些偏差 掘金 掘金 。 剔除无关信息：减少对LLM生成答案的干扰，提高输出质量 掘金 掘金 +1 。 优化排序策略：通过语义相关性或其他评分机制，使最相关的文档优先被使用 知乎 知乎 +1 。 常用Rerank方法与模型 Cohere Rerank：商业闭源模型，根据查询语义对文本进行排序，常与LangChain或LlamaIndex集成使用 知乎 知乎 +1 。 开源模型：如bge-rerank-base、bge-rerank-large，可部署在本地服务中，通过API接口进行Rerank操作 知乎 知乎 +1 。 RRF算法：基础的重排序算法，通过对文档列表进行加权排序实现 CSDN CSDN 。 实现方式 在LangChain中：Rerank通常作为DocumentCompressor或ContextualCompressionRetriever组件使用，可单独调用或与检索器结合，实现二次排序 CSDN CSDN +1 。 在向量数据库中：如Weaviate，可在检索结果返回后调用Rerank模型进行排序，提升相关性 CSDN CSDN +1 。 本地部署：使用TEI（Text Embedding Inherence）工具部署Rerank模型，通过FastAPI接口提供服务，实现自定义Rerank逻辑 知乎 知乎 。"},
        {"title": "Rerank技术详解4", "url": "http://web.com/1", "content": " Rerank（重排序）是对初步检索结果进行精细排序的技术，用于提升检索结果的相关性和大语言模型生成答案的准确性。 Rerank的基本概念 在RAG（检索增强生成）系统中，初步检索通常通过向量检索或关键词匹配快速获取候选文档，但这种排序仅基于表面相似度，容易将不相关或低质量文档排在前面。Rerank的作用就是对这些候选文档进行二次排序，将最相关、最有用的文档排在前面，从而为LLM提供高质量上下文，提高生成答案的准确度和效率 掘金 掘金 +1 。 简单比喻：就像在图书馆快速抓了一堆书，Rerank帮助你从中挑出最有用的几本，使查资料更快更准 掘金 掘金 。 Rerank的作用 克服初步检索局限：向量检索只看向量距离，忽略文本深层语义和逻辑，Rerank可以纠正这些偏差 掘金 掘金 。 剔除无关信息：减少对LLM生成答案的干扰，提高输出质量 掘金 掘金 +1 。 优化排序策略：通过语义相关性或其他评分机制，使最相关的文档优先被使用 知乎 知乎 +1 。 常用Rerank方法与模型 Cohere Rerank：商业闭源模型，根据查询语义对文本进行排序，常与LangChain或LlamaIndex集成使用 知乎 知乎 +1 。 开源模型：如bge-rerank-base、bge-rerank-large，可部署在本地服务中，通过API接口进行Rerank操作 知乎 知乎 +1 。 RRF算法：基础的重排序算法，通过对文档列表进行加权排序实现 CSDN CSDN 。 实现方式 在LangChain中：Rerank通常作为DocumentCompressor或ContextualCompressionRetriever组件使用，可单独调用或与检索器结合，实现二次排序 CSDN CSDN +1 。 在向量数据库中：如Weaviate，可在检索结果返回后调用Rerank模型进行排序，提升相关性 CSDN CSDN +1 。 本地部署：使用TEI（Text Embedding Inherence）工具部署Rerank模型，通过FastAPI接口提供服务，实现自定义Rerank逻辑 知乎 知乎 。"},
    ]
    mock_state = {
        "session_id": "test_rerank_session",
        "rewritten_query": "什么是RRF和Rerank？",
        "rrf_chunks": mock_rrf_chunks,
        "web_search_docs": mock_web_docs,
        "is_stream": False,
    }
    result = node_rerank(mock_state)
    print(result)