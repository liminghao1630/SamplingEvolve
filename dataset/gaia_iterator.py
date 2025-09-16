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
GAIA数据集迭代器
"""
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
import re
from dataset.base import DatasetIterator
from core.llm_client import LLMClient


class GAIAIterator(DatasetIterator):
    """GAIA数据集迭代器"""
    
    def __init__(self, data_path: str = ""):
        """
        初始化GAIA迭代器
        
        Args:
            data_path: parquet文件路径
        """
        # 初始化LLM客户端用于答案评判
        self.llm_client = LLMClient()
        
        # 调用父类初始化
        super().__init__(data_path)
        
        self.logger.info("初始化LLM Judge客户端")
    
    def _load_data(self) -> None:
        """加载数据集"""
        # 加载数据
        self.df = pd.read_parquet(self.data_path)
        self.logger.info(f"加载GAIA数据集: {len(self.df)} 条数据")
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.df)
    

    
    def __next__(self) -> Dict[str, Any]:
        """获取下一个数据项"""
        if self.current_idx >= len(self.df):
            raise StopIteration
        
        row = self.df.iloc[self.current_idx]
        self.current_idx += 1
        
        return self._parse_row(row)
    
    def get_item(self, idx: int) -> Dict[str, Any]:
        """获取指定索引的数据项"""
        if idx < 0 or idx >= len(self.df):
            raise IndexError(f"索引超出范围: {idx}")
        
        row = self.df.iloc[idx]
        return self._parse_row(row)
    

    
    def _parse_row(self, row) -> Dict[str, Any]:
        """解析数据行"""
        # 解析prompt
        prompt_data = row['prompt']
        if isinstance(prompt_data, str):
            prompt_data = json.loads(prompt_data)
        
        # 解析extra_info
        extra_info = row.get('extra_info', {})
        
        # 从extra_info中获取问题文本
        question = extra_info.get('question', '')
        
        # 如果extra_info中没有question，尝试从prompt中获取
        if not question and isinstance(prompt_data, list) and len(prompt_data) > 0:
            question = prompt_data[0].get('content', '')
        
        # 解析ground truth
        ground_truth = row['reward_model'].get('ground_truth', [])
        if hasattr(ground_truth, 'tolist'):
            ground_truth = ground_truth.tolist()
        elif not isinstance(ground_truth, list):
            ground_truth = [ground_truth]
        
        # 获取问题ID
        question_id = extra_info.get('id', f"gaia_{self.current_idx-1}")
        
        return {
            'question_id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'prompt_data': prompt_data,
            'extra_info': extra_info,
            'data_source': row.get('data_source', 'GAIA'),
            'index': extra_info.get('index', self.current_idx - 1)
        }
    
    def get_questions(self, limit: Optional[int] = None) -> List[Tuple[str, str]]:
        """
        获取问题列表
        
        Args:
            limit: 限制返回的问题数量
            
        Returns:
            List of (question_id, question) tuples
        """
        questions = []
        for i in range(min(limit or len(self.df), len(self.df))):
            item = self.get_item(i)
            questions.append((item['question_id'], item['question']))
        return questions
    
    def check_answer(self, question_id: str, answer: str) -> bool:
        """
        使用LLM Judge检查答案是否正确
        
        Args:
            question_id: 问题ID
            answer: 提供的答案
            
        Returns:
            是否正确
        """
        # 查找问题
        item = self.get_item_by_id(question_id)
        if item is None:
            self.logger.warning(f"未找到问题ID: {question_id}")
            return False
        
        question = item['question']
        ground_truth = item['ground_truth']
        
        # 构建LLM Judge的prompt
        judge_prompt = self._build_judge_prompt(question, ground_truth, answer)
        
        try:
            # 调用LLM进行判断
            result = self.llm_client.call_llm(
                messages=[
                    {"role": "system", "content": "你是一个专业的答案评判助手。你需要判断用户提供的答案是否与标准答案等价。请以JSON格式返回结果。"},
                    {"role": "user", "content": judge_prompt}
                ],
                max_tokens=4096,
                temperature=0.1  # 低温度以获得更稳定的判断
            )
            
            # 解析LLM的响应
            content = result['content']
            if content:
                # 尝试解析JSON
                try:
                    # 提取JSON部分（处理可能的额外文本）
                    json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
                    if json_match:
                        json_str = json_match.group(0)
                        judgment = json.loads(json_str)
                        decision = judgment.get('decision', False)
                        reasoning = judgment.get('reasoning', '')
                        
                        self.logger.info(f"LLM Judge结果 - 问题: {question_id}, 决定: {decision}, 理由: {reasoning}")
                        return bool(decision)
                except json.JSONDecodeError as e:
                    self.logger.error(f"JSON解析失败: {e}, 原始内容: {content}")
                    # 降级到关键词匹配
                    return self._fallback_check(content)
            
            # 如果LLM调用失败，降级到原始的字符串匹配方法
            self.logger.warning("LLM Judge无响应，降级到字符串匹配")
            return self._simple_string_match(answer, ground_truth)
            
        except Exception as e:
            self.logger.error(f"LLM Judge失败: {e}, 降级到字符串匹配")
            return self._simple_string_match(answer, ground_truth)
    
    def _build_judge_prompt(self, question: str, ground_truth: List[Any], answer: str) -> str:
        """
        构建LLM Judge的prompt
        
        Args:
            question: 问题文本
            ground_truth: 标准答案列表
            answer: 用户提供的答案
            
        Returns:
            构建好的prompt
        """
        # 将ground_truth列表转换为字符串
        gt_str = ", ".join(str(gt) for gt in ground_truth)
        
        prompt = f"""请判断用户提供的答案是否正确。

问题：{question}

标准答案：{gt_str}

用户答案：{answer}

请分析用户答案是否与标准答案等价。考虑以下因素：
1. 数值是否相等（忽略格式差异，如1000和1,000）
2. 文本是否语义等价（忽略大小写、标点、空格差异）
3. 如果是列表类答案，元素是否完全匹配（顺序可以不同）
4. 日期格式的等价性（如2024-01-01和January 1, 2024）

请返回JSON格式的判断结果：
{{
    "reasoning": "判断理由"   // 简要说明判断的依据
    "decision": true/false,  // true表示答案正确，false表示答案错误
}}

只返回JSON，不要有其他内容。"""
        
        return prompt
    
    def _fallback_check(self, llm_response: str) -> bool:
        """
        当JSON解析失败时的降级检查
        
        Args:
            llm_response: LLM的原始响应
            
        Returns:
            是否正确
        """
        # 查找关键词
        response_lower = llm_response.lower()
        if '"decision": true' in response_lower or '"decision":true' in response_lower:
            return True
        if '"decision": false' in response_lower or '"decision":false' in response_lower:
            return False
        
        # 其他关键词
        positive_keywords = ['正确', 'correct', '等价', 'equivalent', '匹配', 'match', 'yes']
        negative_keywords = ['错误', 'incorrect', '不等价', 'not equivalent', '不匹配', 'not match', 'no']
        
        positive_count = sum(1 for keyword in positive_keywords if keyword in response_lower)
        negative_count = sum(1 for keyword in negative_keywords if keyword in response_lower)
        
        return positive_count > negative_count
    
    def _simple_string_match(self, answer: str, ground_truth: List[Any]) -> bool:
        """
        简单的字符串匹配（作为降级方案）
        
        Args:
            answer: 用户答案
            ground_truth: 标准答案列表
            
        Returns:
            是否匹配
        """
        # 标准化答案比较
        answer = str(answer).strip().lower()
        for gt in ground_truth:
            gt = str(gt).strip().lower()
            if answer == gt:
                return True
        
        # 处理逗号分隔的答案
        if ',' in answer:
            answer_parts = set(p.strip() for p in answer.split(','))
            gt_parts = set()
            for gt in ground_truth:
                if ',' in str(gt):
                    gt_parts.update(p.strip().lower() for p in str(gt).split(','))
                else:
                    gt_parts.add(str(gt).strip().lower())
            
            if answer_parts == gt_parts:
                return True
        
        return False
    
    def get_item_by_id(self, question_id: str) -> Optional[Dict[str, Any]]:
        """根据question_id获取特定问题"""
        for i in range(len(self.df)):
            item = self.get_item(i)
            if item['question_id'] == question_id:
                return item
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取数据集统计信息"""
        base_stats = super().get_statistics()
        base_stats.update({
            'columns': list(self.df.columns),
            'sample_question': self.get_item(0) if len(self.df) > 0 else None
        })
        return base_stats


if __name__ == "__main__":
    # 测试迭代器
    iterator = GAIAIterator()

    print(len(iterator))