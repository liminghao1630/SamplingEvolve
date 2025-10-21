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
轨迹生成器，用于生成新的推理轨迹
"""
import os
import json
from typing import List, Dict, Any, Optional, Union
from .trajectory import Trajectory
from .llm_client import LLMClient
from utils.tools import execute_tool, AVAILABLE_TOOLS
from log.logger import get_logger


class TrajGenerator:
    """
    轨迹生成器，使用Gemini-2.5-pro生成新的轨迹
    支持工具调用和推理内容记录
    """
    
    DEFAULT_SYSTEM_PROMPT = """你是一个专业的问题解决专家。你的任务是回答用户问题，并在需要时主动使用工具获取最新信息。

可用工具：
1. search_api: 搜索网络信息，用于查找最新、最准确的信息
2. link_reader_tool: 读取网页内容，获取详细信息

注意事项：
1. 在最后一行必须通过下面的格式给出最终答案：
Answer: <answer>
"""
    
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        system_prompt: Optional[str] = None,
        enable_tools: bool = True,
    ):
        """
        初始化轨迹生成器
        
        Args:
            llm_client: LLM客户端实例
            system_prompt: 系统提示词
            enable_tools: 是否启用工具调用
            thinking_budget_tokens: 思考预算token数
        """
        self.llm_client = llm_client if llm_client else LLMClient()
        self.system_prompt = system_prompt if system_prompt else self.DEFAULT_SYSTEM_PROMPT
        self.enable_tools = enable_tools
        self.logger = get_logger()
    
    def generate(
        self,
        prompt: str,
        question_id: str,
        reference_trajectories: Optional[List[Trajectory]] = None,
        max_turns: int = 40,
        max_tokens: int = 65536,
        temperature: float = 0.7
    ) -> Trajectory:
        """
        生成新的轨迹
        
        Args:
            prompt: 用户问题或任务描述
            question_id: 问题ID
            reference_trajectories: 参考轨迹列表（用于学习）
            max_turns: 最大对话轮数
            max_tokens: 最大token数
            temperature: 温度参数
            
        Returns:
            生成的轨迹
        """
        # 创建新轨迹
        trajectory = Trajectory(question_id=question_id)
        
        # 构建初始消息
        messages = []
        
        # 添加系统提示
        enhanced_system_prompt = self._enhance_system_prompt(reference_trajectories)
        messages.append({"role": "system", "content": enhanced_system_prompt})
        
        # 添加用户问题
        messages.append({"role": "user", "content": prompt})
        trajectory.add_message("user", prompt)
        
        self.logger.info(f"Starting trajectory generation for question {question_id}")
        
        # 生成轨迹
        for turn in range(max_turns):
            self.logger.debug(f"Turn {turn + 1}/{max_turns}")
            
            # 准备工具定义
            tools = AVAILABLE_TOOLS if self.enable_tools else None
            
            # 调用LLM
            result = self.llm_client.call_llm(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=tools,
                include_thoughts=True
            )
            
            # 提取响应
            content = result.get("content")
            tool_calls = result.get("tool_calls")
            reasoning_content = result.get("reasoning_content")
            
            # 添加assistant消息到轨迹
            trajectory.add_message(
                role="assistant",
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls
            )
            
            # 添加到messages用于下一轮
            assistant_msg = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)
            
            # 记录当前轮次信息
            self.logger.info(f"第 {turn + 1} 轮完成 - 内容长度: {len(content) if content else 0}, 工具调用: {len(tool_calls) if tool_calls else 0}")
            
            # 如果有工具调用，执行工具并记录结果
            if tool_calls:
                self.logger.info(f"检测到 {len(tool_calls)} 个工具调用")
                
                for tool_call in tool_calls:
                    # 将tool_call对象转换为字典（如果是Pydantic对象）
                    if hasattr(tool_call, 'model_dump'):
                        tool_call_dict = tool_call.model_dump()
                    elif hasattr(tool_call, 'dict'):
                        tool_call_dict = tool_call.dict()
                    else:
                        tool_call_dict = tool_call if isinstance(tool_call, dict) else {}
                    
                    # 提取工具信息
                    function_info = tool_call_dict.get("function", {})
                    tool_name = function_info.get("name", "")
                    tool_args = function_info.get("arguments", "{}")
                    tool_call_id = tool_call_dict.get("id", "")
                    
                    self.logger.info(f"执行工具: {tool_name}, 参数: {tool_args}")
                    
                    # 执行工具
                    tool_result = self._execute_tool_call(tool_call_dict)
                    
                    # 添加工具结果到轨迹
                    trajectory.add_message(
                        role="tool",
                        content=tool_result
                    )
                    
                    # 添加到messages（按照OpenAI格式）
                    tool_message = {
                        "role": "tool",
                        "content": json.dumps(tool_result, ensure_ascii=False),
                        "tool_call_id": tool_call_id
                    }
                    messages.append(tool_message)
                    
                    self.logger.info(f"工具 {tool_name} 执行完成")
                
                # 继续下一轮，让模型处理工具结果
                continue
            else:
                # 如果没有工具调用，检查是否完成
                if self._is_answer_complete(content):
                    self.logger.info(f"Trajectory generation completed for question {question_id}")
                    break
        
        return trajectory
    
    def _enhance_system_prompt(self, reference_trajectories: Optional[List[Trajectory]]) -> str:
        """
        基于参考轨迹增强系统提示词

        Args:
            reference_trajectories: 参考轨迹列表

        Returns:
            增强后的系统提示词
        """
        # 首先读取共享记忆文件
        memory_content = self._read_memory()
        enhanced_prompt = self.system_prompt

        # 如果有共享记忆，添加到系统提示前面
        if memory_content:
            memory_section = "\n\n=== 跨题目解题经验（共享记忆） ===\n"
            memory_section += memory_content
            memory_section += "=== 以上为通用解题经验，请在解决问题时参考 ===\n\n"
            enhanced_prompt = self.system_prompt + memory_section

        if not reference_trajectories:
            return enhanced_prompt

        # 分析参考轨迹，提取有用的模式
        enhancement = "\n\n基于历史经验，请注意以下要点：\n"

        # 这里可以添加更复杂的分析逻辑
        # 目前简单地提取一些统计信息
        total_trajs = len(reference_trajectories)
        avg_length = sum(len(t.trajs) for t in reference_trajectories) / total_trajs if total_trajs > 0 else 0

        enhancement += f"- 平均需要{avg_length:.1f}个步骤来解决问题\n"
        enhancement += "- 优先使用搜索获取信息，必要时再读取详细内容\n"
        enhancement += "- 保持答案的准确性和具体性\n"

        return enhanced_prompt + enhancement

    def _read_memory(self) -> str:
        """
        读取共享记忆文件

        Returns:
            记忆文件内容，如果文件不存在或为空则返回空字符串
        """
        memory_file = os.path.join("pool", "memory.txt")

        try:
            if os.path.exists(memory_file):
                with open(memory_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        self.logger.info(f"Loaded {len(content)} characters from memory file")
                        return content
                    else:
                        self.logger.debug("Memory file is empty")
                        return ""
            else:
                self.logger.debug("Memory file does not exist")
                return ""
        except Exception as e:
            self.logger.error(f"Failed to read memory file: {e}")
            return ""
    
    def _execute_tool_call(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行工具调用
        
        Args:
            tool_call: 工具调用信息
            
        Returns:
            工具执行结果
        """
        try:
            # 提取工具信息
            function_info = tool_call.get("function", {})
            tool_name = function_info.get("name", "")
            arguments_str = function_info.get("arguments", "{}")
            
            # 解析参数
            try:
                arguments = json.loads(arguments_str) if isinstance(arguments_str, str) else arguments_str
            except json.JSONDecodeError:
                arguments = {}
            
            self.logger.debug(f"Executing tool: {tool_name} with args: {arguments}")
            
            # 执行工具
            result = execute_tool(tool_name, arguments)
            
            return result
            
        except Exception as e:
            error_msg = f"Tool execution error: {e}"
            self.logger.error(error_msg)
            return {
                "data": error_msg,
                "succeed": False
            }
    
    def _is_answer_complete(self, content: str) -> bool:
        """
        判断答案是否完整
        
        Args:
            content: 回答内容
            
        Returns:
            是否完整
        """
        # 默认认为答案完整
        return True
    
    def generate_from_summary(
        self,
        summary_prompt: str,
        question_id: str,
        reference_trajectories: List[Trajectory],
        **kwargs
    ) -> Trajectory:
        """
        基于轨迹总结生成新轨迹
        
        Args:
            summary_prompt: 总结提示词
            question_id: 问题ID
            reference_trajectories: 参考轨迹列表
            **kwargs: 其他参数传递给generate方法
            
        Returns:
            生成的新轨迹
        """
        # 构建包含总结的提示词
        enhanced_prompt = self._build_summary_prompt(summary_prompt, reference_trajectories)
        
        # 生成新轨迹
        return self.generate(
            prompt=enhanced_prompt,
            question_id=question_id,
            reference_trajectories=reference_trajectories,
            **kwargs
        )
    
    def _build_summary_prompt(
        self,
        base_prompt: str,
        reference_trajectories: List[Trajectory]
    ) -> str:
        """
        构建包含轨迹总结的提示词
        
        Args:
            base_prompt: 基础提示词
            reference_trajectories: 参考轨迹
            
        Returns:
            增强的提示词
        """
        summary = "基于以下历史轨迹的分析：\n\n"
        
        for idx, traj in enumerate(reference_trajectories, 1):
            summary += f"轨迹{idx} (问题ID: {traj.question_id}):\n"
            summary += f"- 步骤数: {len(traj.trajs)}\n"
            summary += f"- Token数: {len(traj)}\n"
            
            # 提取关键信息
            tool_calls_count = sum(
                1 for msg in traj.trajs 
                if msg.get("tool_calls")
            )
            summary += f"- 工具调用次数: {tool_calls_count}\n\n"
        
        summary += f"\n请解决以下问题：\n{base_prompt}"
        
        return summary
    
    def batch_generate(
        self,
        prompts: List[Dict[str, str]],
        **kwargs
    ) -> List[Trajectory]:
        """
        批量生成轨迹
        
        Args:
            prompts: 包含question_id和prompt的字典列表
            **kwargs: 传递给generate方法的参数
            
        Returns:
            生成的轨迹列表
        """
        trajectories = []
        
        for item in prompts:
            question_id = item.get("question_id", "unknown")
            prompt = item.get("prompt", "")
            
            self.logger.info(f"Generating trajectory for question {question_id}")
            
            try:
                trajectory = self.generate(
                    prompt=prompt,
                    question_id=question_id,
                    **kwargs
                )
                trajectories.append(trajectory)
                
            except Exception as e:
                self.logger.error(f"Failed to generate trajectory for {question_id}: {e}")
                # 创建一个错误轨迹
                error_traj = Trajectory(question_id=question_id)
                error_traj.add_message("system", f"Generation failed: {e}")
                trajectories.append(error_traj)
        
        return trajectories


if __name__ == "__main__":
    traj_generator = TrajGenerator()
    traj_generator.generate(
        prompt="请告诉我北京2025年8月28日天气怎么样？",
        question_id="1234567890"
    )