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
ICL (In-Context Learning) 操作器模块
基于多个轨迹的分析和反馈生成新轨迹
"""
from typing import List, Tuple
from .base import Operator
from core import Trajectory


class ICLOperator(Operator):
    """
    ICL操作器
    分析多个轨迹的解题思路，结合所有反馈生成新轨迹
    """
    
    def process(self, trajectories_with_feedback: List[Tuple[Trajectory, bool]], 
                original_question: str, question_id: str) -> Trajectory:
        """
        处理多个轨迹，基于上下文学习生成新轨迹
        
        Args:
            trajectories_with_feedback: 轨迹和反馈的列表
            original_question: 原始问题
            question_id: 新轨迹的问题ID
            
        Returns:
            基于上下文学习生成的新轨迹
        """
        try:
            self.logger.info(f"ICL processing {len(trajectories_with_feedback)} trajectories")
            
            # Step 1: 分析每个轨迹的解题思路
            analyzed_examples = []
            parent_ids = []  # 收集所有父轨迹ID
            
            for i, (trajectory, feedback) in enumerate(trajectories_with_feedback, 1):
                self.logger.info(f"Analyzing trajectory {i}/{len(trajectories_with_feedback)}")
                
                # 记录父轨迹ID
                parent_ids.append(trajectory.get_trajectory_id())
                
                # 分析轨迹
                analysis_prompt = "一段话总结一下这个轨迹的思路，不需要评价"
                analysis = self.analyze_trajectory(trajectory, analysis_prompt)
                
                feedback_str = "✓ 正确" if feedback else "✗ 错误"
                
                analyzed_examples.append({
                    "index": i,
                    "analysis": analysis,
                    "feedback": feedback_str,
                    "is_correct": feedback
                })
            
            # Step 2: 构建ICL提示词
            icl_prompt = self._build_icl_prompt(analyzed_examples, original_question)
            self.logger.info(f"ICL prompt: {icl_prompt}")
            
            # Step 3: 使用generator生成新轨迹
            self.logger.info(f"Generating new trajectory based on {len(analyzed_examples)} examples")
            
            new_trajectory = self.generator.generate(
                prompt=icl_prompt,
                question_id=question_id,
                max_turns=self.max_turns,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # 记录血缘关系：新轨迹来自于所有示例轨迹
            new_trajectory.add_parent_trajectories(parent_ids)
            
            self.logger.info(f"Successfully generated ICL trajectory for question {question_id}, parents: {parent_ids}")
            return new_trajectory
            
        except Exception as e:
            self.logger.error(f"Failed in ICL processing: {e}")
            raise
    
    def _build_icl_prompt(self, analyzed_examples: List[dict], original_question: str) -> str:
        """
        构建ICL提示词
        
        Args:
            analyzed_examples: 分析后的示例列表
            original_question: 原始问题
            
        Returns:
            ICL提示词
        """
        prompt = f"""基于以下多个解题示例，学习并生成更好的解答：

问题：{original_question}

=== 历史解题示例 ===

"""
        
        # 添加每个示例
        for example in analyzed_examples:
            prompt += f"""
原始问题：{original_question}

之前的解题思路：
{example['analysis']}

之前的结果：{example['feedback']}

"""
        
        
        prompt += f"""
=== 任务要求 ===
基于以上示例的经验教训，请重新解答问题：{original_question}"""
        
        return prompt
