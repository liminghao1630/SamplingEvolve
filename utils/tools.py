# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
工具函数模块，提供搜索和网页阅读等功能
"""
import os
import json
import requests
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
from log.logger import get_logger

# 加载环境变量
load_dotenv()

# 获取logger
logger = get_logger()


def search_api(query: str, return_n: int = 10) -> Dict[str, Any]:
    """
    调用SerpAPI作为搜索工具，执行网络搜索查询
    
    Args:
        query (str): 搜索查询关键词或问题
        return_n (int, optional): 返回结果数量，默认为10
        
    Returns:
        dict: 包含搜索结果的字典
            - data: 搜索结果数据或错误信息
            - succeed: 布尔值，表示是否成功
    """

    def filter_key_for_saving_context_length(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        过滤掉不重要的key，只保留重要的key
        """
        kept_keys = ["title", "url", "description"]
        data_new = []
        for item in data:
            item_new = {}
            for key in kept_keys:
                if key in item:
                    item_new[key] = item[key]
            data_new.append(item_new)
        return data_new

    # 构建搜索API的URL
    base_url = os.getenv("SEARCH_API_URL", "")
    params = {
        "query": query,
        "num": return_n,
        "start": 0,
        "engine": "google",
        "location": "cn"
    }
    
    logger.info(f"Searching for: {query}")
    
    try:
        # 发送GET请求
        response = requests.get(base_url, params=params, timeout=30)
        
        # 检查请求是否成功
        if response.status_code == 200:
            data = response.json()
            
            # 处理不同的响应格式
            if isinstance(data, dict):
                results_count = len(data.get('results', []))
                logger.info(f"Search successful, got {results_count} results")
            elif isinstance(data, list):
                logger.info(f"Search successful, got {len(data)} results")
                # 将列表包装成标准格式
                data = filter_key_for_saving_context_length(data)
                data = {"results": data}
            else:
                logger.info(f"Search successful, got response of type {type(data)}")
            
            return {
                "data": data,
                "succeed": True
            }
        else:
            error_msg = f"请求失败，状态码: {response.status_code}"
            logger.error(error_msg)
            return {
                "data": error_msg,
                "succeed": False
            }
            
    except requests.exceptions.Timeout:
        error_msg = "搜索请求超时"
        logger.error(error_msg)
        return {
            'data': error_msg,
            'succeed': False
        }
    except requests.exceptions.RequestException as e:
        error_msg = f"搜索请求失败: {e}"
        logger.error(error_msg)
        return {
            'data': error_msg,
            'succeed': False
        }
    except Exception as e:
        error_msg = f"Search API调用失败，错误信息: {e}"
        logger.error(error_msg)
        return {
            'data': error_msg,
            'succeed': False
        }


def link_reader_tool(url: str) -> Dict[str, Any]:
    """
    调用网页阅读工具读取指定URL网页内容，返回markdown格式的网页内容
    
    Args:
        url (str): 需要读取内容的网页URL地址
        
    Returns:
        dict: 包含网页内容的字典
            - data: markdown格式的网页内容（成功时）
            - succeed: 布尔值，表示是否成功
            - error_message: 错误信息（仅在失败时）
    """
    logger.info(f"Reading link: {url}")
    
    from bytedance.bandai_mcp_host import read_link # 内部工具，这里需要自行切换为公开LinkReader
    
    # 使用LinkReader抓取网页内容
    link_result = read_link(url)
    if link_result.status.is_succeeded():
        logger.info(f"Successfully read content from {url}")
        return {
            "data": link_result.result,
            'succeed': True
        }
    else:
        error_msg = f"LinkReader工具调用失败，状态码: {link_result.status}"
        logger.error(error_msg)
        return {
            'error_message': error_msg,
            'succeed': False
        }


def link_summary_tool(question: str, url: List[str] | str) -> Dict[str, Any]:
    """
    调用网页总结工具，根据问题对指定URL的网页内容进行总结

    Args:
        question (str): 需要回答的问题或总结要求
        url (List[str] | str): 需要总结的网页URL地址，可以是单个URL字符串或URL列表

    Returns:
        dict: 包含总结结果的字典
            - data: 网页内容的总结（成功时）
            - succeed: 布尔值，表示是否成功
            - error_message: 错误信息（仅在失败时）
    """
    logger.info(f"Summarizing link(s) for question: {question}")

    from bytedance.bandai_mcp_host import link_summary

    # 使用link_summary总结网页内容
    summary_result = link_summary(question, url)
    if summary_result.status.is_succeeded():
        logger.info(f"Successfully summarized content from {url}")
        return {
            "data": summary_result.result,
            'succeed': True
        }
    else:
        error_msg = f"LinkSummary工具调用失败，状态码: {summary_result.status}"
        logger.error(error_msg)
        return {
            'error_message': error_msg,
            'succeed': False
        }


def memory_write_tool(tip: str) -> Dict[str, Any]:
    """
    写入跨题目的解题经验到共享记忆文件中

    Args:
        tip (str): 需要记录的解题经验或技巧

    Returns:
        dict: 包含写入结果的字典
            - data: 成功消息
            - succeed: 布尔值，表示是否成功
            - error_message: 错误信息（仅在失败时）
    """
    logger.info(f"Writing tip to memory: {tip[:50]}...")

    try:
        # 确保pool目录存在
        memory_dir = "pool"
        if not os.path.exists(memory_dir):
            os.makedirs(memory_dir)
            logger.info(f"Created directory: {memory_dir}")

        memory_file = os.path.join(memory_dir, "memory.txt")

        # 读取现有内容，获取当前的条目数量
        existing_tips = []
        if os.path.exists(memory_file):
            with open(memory_file, 'r', encoding='utf-8') as f:
                existing_tips = f.readlines()

        # 计算新的编号
        next_number = len(existing_tips) + 1

        # 格式化新的tip（添加编号）
        formatted_tip = f"{next_number}. {tip}\n"

        # 追加写入
        with open(memory_file, 'a', encoding='utf-8') as f:
            f.write(formatted_tip)

        success_msg = f"Successfully wrote tip #{next_number} to memory"
        logger.info(success_msg)
        return {
            "data": success_msg,
            "succeed": True
        }

    except Exception as e:
        error_msg = f"Failed to write to memory: {e}"
        logger.error(error_msg)
        return {
            "error_message": error_msg,
            "succeed": False
        }



def execute_tool(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """
    执行指定的工具函数
    
    Args:
        tool_name: 工具名称
        arguments: 工具参数
        
    Returns:
        工具执行结果
    """
    logger.debug(f"Executing tool: {tool_name} with arguments: {arguments}")
    
    # 工具映射
    tools_map = {
        "search_api": search_api,
        # "link_reader_tool": link_reader_tool,
        "link_summary_tool": link_summary_tool,
        "memory_write_tool": memory_write_tool,
    }
    
    if tool_name not in tools_map:
        error_msg = f"Unknown tool: {tool_name}"
        logger.error(error_msg)
        return {
            "data": error_msg,
            "succeed": False
        }
    
    try:
        # 执行工具
        tool_func = tools_map[tool_name]
        result = tool_func(**arguments)
        
        logger.info(f"Tool {tool_name} executed successfully")
        return result
        
    except Exception as e:
        error_msg = f"Tool execution failed: {e}"
        logger.error(error_msg)
        return {
            "data": error_msg,
            "succeed": False
        }


# 工具定义，用于传给LLM
AVAILABLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_api",
            "description": "调用搜索API执行网络搜索查询",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索查询关键词或问题"
                    },
                    "return_n": {
                        "type": "integer",
                        "description": "返回结果数量",
                        "default": 10
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "link_summary_tool",
            "description": "根据问题对指定URL的网页内容进行总结",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "需要回答的问题或总结要求"
                    },
                    "url": {
                        "oneOf": [
                            {
                                "type": "string",
                                "description": "单个网页URL地址"
                            },
                            {
                                "type": "array",
                                "items": {
                                    "type": "string"
                                },
                                "description": "多个网页URL地址列表"
                            }
                        ],
                        "description": "需要总结的网页URL地址，可以是单个URL或URL列表"
                    }
                },
                "required": ["question", "url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "memory_write_tool",
            "description": "将跨题目的解题经验和技巧写入共享记忆文件，用于记录通用的解题方法、注意事项或成功的策略模式",
            "parameters": {
                "type": "object",
                "properties": {
                    "tip": {
                        "type": "string",
                        "description": "需要记录的解题经验或技巧，应该是通用的、可复用的知识"
                    }
                },
                "required": ["tip"]
            }
        }
    }
]

    # {
    #     "type": "function",
    #     "function": {
    #         "name": "link_reader_tool",
    #         "description": "读取指定URL的网页内容",
    #         "parameters": {
    #             "type": "object",
    #             "properties": {
    #                 "url": {
    #                     "type": "string",
    #                     "description": "需要读取的网页URL地址"
    #                 }
    #             },
    #             "required": ["url"]
    #         }
    #     }
    # },

if __name__ == "__main__":
    # print(link_reader_tool("https://weather.cma.cn/web/weather/54511.html"))
    print(link_summary_tool("请总结一下这个网页的内容", "https://weather.cma.cn/web/weather/54511.html"))