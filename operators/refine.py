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
Refine操作器模块
基于单个轨迹的分析和反馈生成新轨迹
"""
from typing import Optional
from .base import Operator
from core import Trajectory


class RefineOperator(Operator):
    """
    Refine操作器
    分析单个轨迹的解题思路，结合反馈生成改进的新轨迹
    """
    
    def process(self, trajectory: Trajectory, feedback: bool, 
                original_question: str, question_id: str) -> Trajectory:
        """
        处理单个轨迹，生成改进版本
        
        Args:
            trajectory: 原始轨迹
            feedback: 反馈（True: 正确, False: 错误）
            original_question: 原始问题
            question_id: 新轨迹的问题ID
            
        Returns:
            改进后的新轨迹
        """
        try:
            self.logger.info(f"Refining trajectory for question {trajectory.question_id}")
            
            # Step 1: 分析原轨迹的解题思路（压缩长度）
            analysis_prompt = "一段话总结一下这个轨迹的思路，不需要评价"
            analysis = self.analyze_trajectory(trajectory, analysis_prompt)
            
            # Step 2: 构建改进提示词
            feedback_str = "正确" if feedback else "错误"
            
            refine_prompt = f"""基于以下信息，请重新解答问题：

原始问题：{original_question}

之前的解题思路：
{analysis}

之前的结果：{feedback_str}

"""
            
            if feedback:
                refine_prompt += """之前的解答是正确的，请保持相同的思路，但可以优化步骤和表达。

请重新解答问题："""
            else:
                refine_prompt += """之前的解答是错误的，请分析可能的错误原因并采用新的方法。

请重新解答问题："""
            
            refine_prompt += f"\n{original_question}"
            
            # Step 3: 使用generator生成新轨迹
            self.logger.info(f"Generating refined trajectory with feedback: {feedback_str}")
            self.logger.info(f"Refine prompt: {refine_prompt}")
            
            new_trajectory = self.generator.generate(
                prompt=refine_prompt,
                question_id=question_id,
                max_turns=self.max_turns,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # 记录血缘关系：新轨迹来自于原轨迹
            parent_id = trajectory.get_trajectory_id()
            new_trajectory.add_parent_trajectory(parent_id)
            
            self.logger.info(f"Successfully refined trajectory for question {question_id}, parent: {parent_id}")
            return new_trajectory
            
        except Exception as e:
            self.logger.error(f"Failed to refine trajectory: {e}")
            raise
