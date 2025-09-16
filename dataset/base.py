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
数据集抽象基类
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from log import setup_logger


class DatasetIterator(ABC):
    """数据集迭代器抽象基类"""
    
    def __init__(self, data_path: str):
        """
        初始化数据集迭代器
        
        Args:
            data_path: 数据文件路径
        """
        self.logger = setup_logger(self.__class__.__name__)
        self.data_path = Path(data_path)
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"数据集不存在: {self.data_path}")
        
        # 当前索引
        self.current_idx = 0
        
        # 子类需要实现数据加载
        self._load_data()
        
    @abstractmethod
    def _load_data(self) -> None:
        """加载数据集 - 子类必须实现"""
        pass
    
    @abstractmethod
    def __len__(self) -> int:
        """返回数据集大小 - 子类必须实现"""
        pass
    
    def __iter__(self):
        """迭代器接口"""
        self.current_idx = 0
        return self
    
    @abstractmethod
    def __next__(self) -> Dict[str, Any]:
        """获取下一个数据项 - 子类必须实现"""
        pass
    
    @abstractmethod
    def get_item(self, idx: int) -> Dict[str, Any]:
        """
        获取指定索引的数据项 - 子类必须实现
        
        Args:
            idx: 数据索引
            
        Returns:
            数据项字典
        """
        pass
    
    def get_batch(self, indices: List[int]) -> List[Dict[str, Any]]:
        """
        批量获取数据项
        
        Args:
            indices: 索引列表
            
        Returns:
            数据项列表
        """
        return [self.get_item(idx) for idx in indices]
    
    @abstractmethod
    def get_questions(self, limit: Optional[int] = None) -> List[Tuple[str, str]]:
        """
        获取问题列表 - 子类必须实现
        
        Args:
            limit: 限制返回的问题数量
            
        Returns:
            List of (question_id, question_text) tuples
        """
        pass
    
    @abstractmethod
    def check_answer(self, question_id: str, answer: str) -> bool:
        """
        检查答案是否正确 - 子类必须实现
        
        Args:
            question_id: 问题ID
            answer: 提供的答案
            
        Returns:
            是否正确
        """
        pass
    
    @abstractmethod
    def get_item_by_id(self, question_id: str) -> Optional[Dict[str, Any]]:
        """
        根据ID获取特定问题 - 子类必须实现
        
        Args:
            question_id: 问题ID
            
        Returns:
            数据项字典，如果未找到返回None
        """
        pass
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取数据集统计信息
        
        Returns:
            统计信息字典
        """
        return {
            'total_questions': len(self),
            'data_source': self.__class__.__name__.replace('Iterator', ''),
            'data_path': str(self.data_path),
        }
