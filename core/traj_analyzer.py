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
轨迹分析器，用于分析和评估轨迹
"""
from typing import Optional, Dict, Any, Union
from string import Template
from .trajectory import Trajectory
from .llm_client import LLMClient
from log.logger import get_logger
import json


class TrajAnalyzer:
    """
    轨迹分析器，使用LLM分析轨迹质量和特征
    """
    
    DEFAULT_SYSTEM_PROMPT = """你是一个专业的AI轨迹分析专家。你的任务是分析根据用户需求分析任务的推理轨迹。"""
    
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        system_prompt: Optional[str] = None
    ):
        """
        初始化轨迹分析器
        
        Args:
            llm_client: LLM客户端实例，如果不提供则创建新实例
            system_prompt: 系统提示词，如果不提供则使用默认值
        """
        self.llm_client = llm_client if llm_client else LLMClient()
        self.system_prompt = system_prompt if system_prompt else self.DEFAULT_SYSTEM_PROMPT
        self.logger = get_logger()
    
    def analyze(
        self,
        trajectory: Union[Trajectory, Dict[str, Any]],
        analysis_prompt: str,
        include_system_prompt: bool = True,
        max_tokens: int = 2000,
        temperature: float = 0.7
    ) -> str:
        """
        分析轨迹
        
        Args:
            trajectory: 轨迹实例或轨迹数据字典
            analysis_prompt: 分析需求提示词
            include_system_prompt: 是否包含系统提示词
            max_tokens: 最大生成token数
            temperature: 温度参数
            
        Returns:
            分析结果文本
        """
        # 将轨迹转换为Trajectory实例
        if isinstance(trajectory, dict):
            trajectory = Trajectory.from_json(trajectory)
        
        # 构建分析提示
        full_prompt = self._build_analysis_prompt(trajectory, analysis_prompt)
        self.logger.info(f"Full prompt: {full_prompt}")
        
        # 构建消息
        messages = []
        if include_system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": full_prompt})
        
        # 调用LLM进行分析
        self.logger.info(f"Analyzing trajectory {trajectory.question_id}")
        
        try:
            result = self.llm_client.call_llm(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                include_thoughts=True,  # 启用thinking模式
                thinking_budget_tokens=1000
            )
            
            # 获取分析结果
            analysis_result = result.get("content")
            if not analysis_result:
                # 如果没有content，尝试使用reasoning_content
                analysis_result = result.get("reasoning_content", "分析失败：未获取到分析结果")

            # 后处理分析结果
            analysis_result = self._post_process_analysis_result(analysis_result)
            
            self.logger.info(f"Analysis completed for trajectory {trajectory.question_id}")
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"Analysis failed: {e}")
            return f"分析失败：{str(e)}"
    
    def _build_analysis_prompt(self, trajectory: Trajectory, analysis_prompt: str) -> str:
        """
        构建完整的分析提示词
        
        Args:
            trajectory: 轨迹实例
            analysis_prompt: 用户提供的分析需求
            
        Returns:
            完整的分析提示词
        """
        # 使用模板构建提示词
        template = Template("""
请分析以下GAIA任务轨迹：

问题ID: $question_id
轨迹长度: $traj_length 条消息
Token数量: $token_count

轨迹内容：
$trajectory_content

分析需求：
$analysis_prompt

请使用Json格式返回分析结果，必须包含以下字段：
- question_id: 问题ID
- traj_length: 轨迹长度
- token_count: Token数量
- analysis_result: 分析结果
""")
        
        # 将轨迹转换为可读格式
        trajectory_content = trajectory.to_jsonl_str()
        # trajectory_content = self._format_trajectory(trajectory)
        
        # 填充模板
        prompt = template.substitute(
            question_id=trajectory.question_id,
            traj_length=len(trajectory.trajs),
            token_count=len(trajectory),
            trajectory_content=trajectory_content,
            analysis_prompt=analysis_prompt
        )
        
        return prompt

    def _post_process_analysis_result(self, analysis_result: str) -> str:
        """
        后处理分析结果
        """
        if analysis_result.startswith("```json"):
            analysis_result = analysis_result[7:]
        if analysis_result.endswith("```"):
            analysis_result = analysis_result[:-3]
        try:
            analysis_result = json.loads(analysis_result)
            assert "question_id" in analysis_result
            assert "traj_length" in analysis_result
            assert "token_count" in analysis_result
            assert "analysis_result" in analysis_result
        except Exception as e:
            self.logger.error(f"Analysis result post-processing failed: {e}")
            return analysis_result
        return analysis_result["analysis_result"]
    
    def _format_trajectory(self, trajectory: Trajectory) -> str:
        """
        格式化轨迹内容为可读文本
        
        Args:
            trajectory: 轨迹实例
            
        Returns:
            格式化的轨迹文本
        """
        formatted_lines = []
        
        for idx, message in enumerate(trajectory.trajs, 1):
            role = message.get("role", "unknown")
            content = message.get("content", "")
            
            # 处理内容
            if isinstance(content, str):
                content_str = content
            else:
                # 如果是结构化内容，转换为字符串
                import json
                content_str = json.dumps(content, ensure_ascii=False, indent=2)
            
            # 添加消息头
            formatted_lines.append(f"\n--- 消息 {idx} ({role}) ---")
            formatted_lines.append(content_str)
            
            # 添加推理内容（如果有）
            if "reasoning_content" in message:
                formatted_lines.append(f"\n[推理过程]: {message['reasoning_content']}")
            
            # 添加工具调用（如果有）
            if "tool_calls" in message and message["tool_calls"]:
                formatted_lines.append("\n[工具调用]:")
                for tool_call in message["tool_calls"]:
                    if isinstance(tool_call, dict):
                        tool_name = tool_call.get("function", {}).get("name", "unknown")
                        tool_args = tool_call.get("function", {}).get("arguments", "{}")
                        formatted_lines.append(f"  - {tool_name}: {tool_args}")
        
        return "\n".join(formatted_lines)
    