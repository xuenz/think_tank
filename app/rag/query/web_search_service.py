import asyncio
import json

from agents.mcp import MCPServerStreamableHttp

from app.rag.query.config import HYBRID_SEARCH_LIMIT_NUMBER
from app.shared.runtime.logger import logger, step_log
from app.process.query.agent.state import QueryGraphState
from langchain_mcp_adapters.client import MultiServerMCPClient
from app.infra.config.providers import infra_config

@step_log("get_data_and_validate")
def get_data_and_validate(state:QueryGraphState) -> str:
    rewritten_query = state.get("rewritten_query")
    if not rewritten_query :
        logger.info(f"rewritten_query为空,业务无法继续，提前终止!!")
        raise ValueError(f"rewritten_query为空,业务无法继续，提前终止!!")
    return rewritten_query

@step_log("web_search_mcp")
async def web_search_mcp(rewritten_query:str):
    # openai mcp服务
    async with MCPServerStreamableHttp(
        name="bailian web search",
        params={
            "url":infra_config.mcp_config.mcp_base_url,
            "headers":{"Authorization": f"Bearer {infra_config.mcp_config.api_key}"},
            "timeout":10,
        },
        cache_tools_list=True,
        max_retry_attempts=3
    ) as server:
        tool_list = await server.list_tools()
        logger.info(f"查询到当前服务下的工具列表:{tool_list}")
        result = await server.call_tool(
            tool_name="bailian_web_search",
            arguments={
                "query":rewritten_query,
                "count":HYBRID_SEARCH_LIMIT_NUMBER
            }
        )
        logger.info(f"调用bailian_web_search工具,搜索:{rewritten_query},对应结果:{result}")
        return result




@step_log("search_by_web")
def search_by_web(state: QueryGraphState) -> QueryGraphState:
    """
    网络搜索服务：
    1. 通过 MCP 协议异步调用百炼联网搜索接口
    2. 将用户的查询转化为实时的、结构化的网络搜索结果
    3. 包含标题、链接和摘要
    4. 回写 web_search_docs
    """
    rewritten_query = get_data_and_validate(state)
    result = asyncio.run(web_search_mcp(rewritten_query))
    result_json = result.content[0].text
    result_dict = json.loads(result_json)
    web_search_docs_mcp = result_dict.get("pages",[])
    web_search_docs = [
        {
            "content":item.get("snippet",""),
            "title":item.get("title",""),
            "url":item.get("url",""),
            "type":"web"
        }
        for item in web_search_docs_mcp
    ]
    state['web_search_docs'] = web_search_docs
    logger.info(f"基于{rewritten_query}的问题,进行联网搜索,获取的答案为:{web_search_docs}")

    return state

