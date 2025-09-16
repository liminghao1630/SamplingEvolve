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
大模型调用器，用于调用Azure OpenAI API
"""
import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import openai
from openai import AzureOpenAI
from log.logger import get_logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed, before_sleep_log
import logging


class LLMClient:
    """
    LLM客户端，用于调用Azure OpenAI API进行文本分析
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_version: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        """
        初始化LLM客户端
        
        Args:
            api_key: API密钥，如果不提供则从环境变量读取
            endpoint: API端点，如果不提供则从环境变量读取
            api_version: API版本，如果不提供则从环境变量读取
            model_name: 模型名称，如果不提供则从环境变量读取
        """
        # 加载环境变量
        load_dotenv()
        
        self.logger = get_logger()
        
        # 获取配置
        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY", "")
        self.logger.info(f"API Key: {self.api_key}")
        self.endpoint = endpoint or os.getenv(
            "AZURE_OPENAI_ENDPOINT", ""
        )
        self.api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "")
        self.model_name = model_name or os.getenv("MODEL_NAME", "gemini-2.5-pro")
        
        # 初始化客户端
        self.client = AzureOpenAI(
            azure_endpoint=self.endpoint,
            api_version=self.api_version,
            api_key=self.api_key,
        )
        
        # 用于跟踪token使用
        self.total_tokens_used = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0
        
        self.logger.info(f"LLMClient initialized with model: {self.model_name}")
    
    @retry(
        retry=retry_if_exception(lambda exc: any(keyword in str(exc).lower() for keyword in [
            "reach token limit", 
            "qpm limit", 
        ])),
        wait=wait_fixed(2),  # 每次重试等待2秒
        # before_sleep=before_sleep_log(get_logger(), logging.WARNING)
    )
    def call_llm(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 65536,
        temperature: float = 0.7,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        include_thoughts: bool = False,
        thinking_budget_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        调用LLM进行文本生成
        
        Args:
            messages: OpenAI格式的消息列表
            max_tokens: 最大生成token数
            temperature: 温度参数
            tools: 工具定义列表（可选）
            tool_choice: 工具选择策略（可选）
            thinking_budget_tokens: 思考预算token数（用于Gemini）
            include_thoughts: 是否包含思考过程（用于Gemini）
            **kwargs: 其他参数
            
        Returns:
            包含completion和使用统计的字典
        """
        # 构建请求参数
        request_params = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        
        # 添加工具相关参数
        if tools:
            request_params["tools"] = tools
            if tool_choice:
                request_params["tool_choice"] = tool_choice
        
        # 添加额外的headers和body（用于Gemini的thinking功能）
        extra_headers = kwargs.get("extra_headers", {})
        extra_headers["X-TT-LOGID"] = ""
        
        extra_body = kwargs.get("extra_body", {})
        if include_thoughts:
            if thinking_budget_tokens is None:
                thinking_budget_tokens = -1 # 动态思考
            extra_body["thinking"] = {
                "include_thoughts": include_thoughts,
                "budget_tokens": thinking_budget_tokens
            }
        
        if extra_headers:
            request_params["extra_headers"] = extra_headers
        if extra_body:
            request_params["extra_body"] = extra_body
        
        # 调用API
        self.logger.debug(f"Calling LLM with {len(messages)} messages")
        completion = self.client.chat.completions.create(**request_params)
        # print(completion.model_dump_json())  # 调试用
        
        # 统计token使用
        if hasattr(completion, 'usage') and completion.usage:
            # 提取各种token数量
            prompt_tokens = getattr(completion.usage, 'prompt_tokens', None)
            completion_tokens = getattr(completion.usage, 'completion_tokens', None)
            total_tokens = getattr(completion.usage, 'total_tokens', None)
            reasoning_tokens = getattr(completion.usage, 'reasoning_tokens', None)
            
            # 更新统计（只有非None的值才更新）
            if prompt_tokens is not None:
                self.total_prompt_tokens += prompt_tokens
            if completion_tokens is not None:
                self.total_completion_tokens += completion_tokens
            if total_tokens is not None:
                self.total_tokens_used += total_tokens
            if reasoning_tokens is not None:
                self.total_reasoning_tokens += reasoning_tokens
            
            # 记录日志
            token_info = []
            if prompt_tokens is not None:
                token_info.append(f"Prompt: {prompt_tokens}")
            if completion_tokens is not None:
                token_info.append(f"Completion: {completion_tokens}")
            if reasoning_tokens is not None:
                token_info.append(f"Reasoning: {reasoning_tokens}")
            if total_tokens is not None:
                token_info.append(f"Total: {total_tokens}")
            
            if token_info:
                self.logger.info(f"Token usage - {', '.join(token_info)}")
        
        # 构建返回结果
        result = {
            "completion": completion,
            "content": completion.choices[0].message.content if completion.choices else None,
            "tool_calls": completion.choices[0].message.tool_calls if completion.choices and hasattr(completion.choices[0].message, 'tool_calls') else None,
            "reasoning_content": None,  # 如果有reasoning content，需要从响应中提取
            "usage": {
                "prompt_tokens": getattr(completion.usage, 'prompt_tokens', None) if hasattr(completion, 'usage') and completion.usage else None,
                "completion_tokens": getattr(completion.usage, 'completion_tokens', None) if hasattr(completion, 'usage') and completion.usage else None,
                "reasoning_tokens": getattr(completion.usage, 'reasoning_tokens', None) if hasattr(completion, 'usage') and completion.usage else None,
                "total_tokens": getattr(completion.usage, 'total_tokens', None) if hasattr(completion, 'usage') and completion.usage else None,
            }
        }
        
        # 尝试提取reasoning content（如果存在）
        if hasattr(completion.choices[0], 'message') and hasattr(completion.choices[0].message, 'reasoning_content'):
            result["reasoning_content"] = completion.choices[0].message.reasoning_content
        
        return result
    
    def get_token_stats(self) -> Dict[str, int]:
        """
        获取token使用统计
        
        Returns:
            包含token使用统计的字典
        """
        return {
            "total_tokens": self.total_tokens_used,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "reasoning_tokens": self.total_reasoning_tokens
        }
    
    def reset_token_stats(self) -> None:
        """重置token使用统计"""
        self.total_tokens_used = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0
        self.logger.info("Token statistics reset")


if __name__ == "__main__":
    # 测试代码
    client = LLMClient()
    result = client.call_llm(
        messages=[
            {"role": "user", "content": "请用一句话回答：1+1等于几？"}
        ],
        max_tokens=4096,
        temperature=0.8,
        include_thoughts=True,
    )
    
    print("\n=== 测试结果 ===")
    print(f"Content: {result['content']}")
    print(f"Reasoning: {result['reasoning_content']}")
    print("\n=== Token使用情况 ===")
    for key, value in result['usage'].items():
        if value is not None:
            print(f"{key}: {value}")
    
    print("\n=== 累计统计 ===")
    stats = client.get_token_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")