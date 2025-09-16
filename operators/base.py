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
操作器基类模块
定义操作器的抽象接口
"""
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple
from core import Trajectory, TrajAnalyzer, TrajGenerator
from log.logger import get_logger


class Operator(ABC):
    """
    操作器抽象基类
    所有操作器必须实现process方法
    """
    
    def __init__(self, max_turns: int = 40, max_tokens: int = 65536, temperature: float = 0.7):
        """初始化操作器"""
        self.logger = get_logger()
        self.analyzer = TrajAnalyzer()
        self.generator = TrajGenerator()

        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.temperature = temperature
    
    @abstractmethod
    def process(self, *args, **kwargs) -> Trajectory:
        """
        处理轨迹的抽象方法
        
        Returns:
            生成的新轨迹
        """
        pass
    
    def analyze_trajectory(self, trajectory: Trajectory, prompt: str = "一段话总结一下这个轨迹的思路，不需要评价") -> str:
        """
        分析轨迹的通用方法
        
        Args:
            trajectory: 要分析的轨迹
            prompt: 分析提示词
            
        Returns:
            分析结果
        """
        try:
            result = self.analyzer.analyze(
                trajectory=trajectory,
                analysis_prompt=prompt,
                max_tokens=8192,
                temperature=0.7
            )
            return result
        except Exception as e:
            self.logger.error(f"Failed to analyze trajectory: {e}")
            return f"分析失败: {e}"
