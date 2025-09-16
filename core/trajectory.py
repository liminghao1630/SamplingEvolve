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
轨迹类，用于管理和存储GAIA任务的推理轨迹
"""
import json
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
from transformers import AutoTokenizer
from log.logger import get_logger


class Trajectory:
    """
    轨迹类，包含OpenAI格式的messages
    每个message包含role, content, reasoning_content(optional), tool_calls(optional)等
    """
    
    # 类级别的共享tokenizer，懒加载
    _shared_tokenizer = None
    _tokenizer_load_failed = False
    
    @classmethod
    def _get_shared_tokenizer(cls):
        """
        获取共享的tokenizer，懒加载模式
        
        Returns:
            共享的tokenizer实例或None（如果加载失败）
        """
        if cls._shared_tokenizer is None and not cls._tokenizer_load_failed:
            try:
                cls._shared_tokenizer = AutoTokenizer.from_pretrained(
                    "/mnt/bn/bandai-lf/shared/models/Qwen3-14B",
                    trust_remote_code=True
                )
                get_logger().info("成功加载共享Qwen tokenizer")
            except Exception as e:
                cls._tokenizer_load_failed = True
                get_logger().warning(f"无法加载Qwen tokenizer，将使用估算方式: {e}")
        
        return cls._shared_tokenizer
    
    def __init__(self, question_id: str, trajs: Optional[List[Dict[str, Any]]] = None, iteration_round: int = 0,
                 parent_trajectories: Optional[List[str]] = None, trajectory_id: Optional[str] = None):
        """
        初始化轨迹
        
        Args:
            question_id: GAIA题目ID
            trajs: OpenAI格式的messages列表
            iteration_round: 当前迭代轮数
            parent_trajectories: 父轨迹ID列表，记录血缘关系
            trajectory_id: 轨迹唯一ID，如果没有提供会在需要时自动生成
        """
        self.question_id = question_id
        self.trajs = trajs if trajs is not None else []
        self._iteration_round = iteration_round  # 当前迭代轮数（私有属性）
        self.parent_trajectories = parent_trajectories if parent_trajectories is not None else []  # 父轨迹ID列表
        self.trajectory_id = trajectory_id  # 轨迹唯一ID
        self._locked = False  # 锁定标志，一旦生成ID后将被锁定
        self.logger = get_logger()
    
    def _check_locked(self) -> None:
        """
        检查轨迹是否已锁定
        
        Raises:
            RuntimeError: 如果轨迹已锁定
        """
        if self._locked:
            raise RuntimeError(f"Trajectory {self.trajectory_id} is locked. Cannot modify after ID generation.")
    
    @property
    def iteration_round(self) -> int:
        """获取迭代轮数"""
        return self._iteration_round
    
    @iteration_round.setter
    def iteration_round(self, value: int) -> None:
        """
        设置迭代轮数
        
        Args:
            value: 迭代轮数
            
        Raises:
            RuntimeError: 如果轨迹已锁定
        """
        self._check_locked()
        self._iteration_round = value
    
    def add_message(
        self, 
        role: str, 
        content: Union[str, List[Dict[str, Any]], Dict[str, Any], None], 
        reasoning_content: Optional[str] = None,
        tool_calls: Optional[List[Any]] = None
    ) -> None:
        """
        添加一条消息到轨迹
        
        Args:
            role: 角色 (user/assistant/system/tool)
            content: 消息内容，可以是字符串、结构化内容或None
            reasoning_content: 推理内容（可选）
            tool_calls: 工具调用信息（可选）
            
        Raises:
            RuntimeError: 如果轨迹已锁定
        """
        self._check_locked()
        message = {"role": role, "content": content}
        
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content
            
        if tool_calls is not None:
            # 将tool_calls转换为可序列化的格式
            serializable_tool_calls = []
            for tool_call in tool_calls:
                if hasattr(tool_call, 'model_dump'):
                    # Pydantic v2
                    serializable_tool_calls.append(tool_call.model_dump())
                elif hasattr(tool_call, 'dict'):
                    # Pydantic v1
                    serializable_tool_calls.append(tool_call.dict())
                elif isinstance(tool_call, dict):
                    serializable_tool_calls.append(tool_call)
                else:
                    # 尝试转换为字典
                    try:
                        import json
                        serializable_tool_calls.append(json.loads(str(tool_call)))
                    except:
                        self.logger.warning(f"Could not serialize tool_call: {type(tool_call)}")
            
            if serializable_tool_calls:
                message["tool_calls"] = serializable_tool_calls
            
        self.trajs.append(message)
        self.logger.debug(f"Added message with role '{role}' to trajectory {self.question_id}")
    
    def add_parent_trajectory(self, parent_id: str) -> None:
        """
        添加父轨迹ID
        
        Args:
            parent_id: 父轨迹的ID
            
        Raises:
            RuntimeError: 如果轨迹已锁定
        """
        self._check_locked()
        if parent_id not in self.parent_trajectories:
            self.parent_trajectories.append(parent_id)
            self.logger.debug(f"Added parent trajectory {parent_id} to trajectory {self.question_id}")
    
    def add_parent_trajectories(self, parent_ids: List[str]) -> None:
        """
        批量添加父轨迹ID
        
        Args:
            parent_ids: 父轨迹ID列表
            
        Raises:
            RuntimeError: 如果轨迹已锁定
        """
        for parent_id in parent_ids:
            self.add_parent_trajectory(parent_id)
    
    def get_parent_trajectories(self) -> List[str]:
        """
        获取父轨迹ID列表
        
        Returns:
            父轨迹ID列表
        """
        return self.parent_trajectories.copy()
    
    def get_trajectory_id(self) -> str:
        """
        获取轨迹ID，如果没有则生成一个。一旦生成ID，轨迹将被锁定，不能再修改。
        
        Returns:
            轨迹唯一ID
            
        Raises:
            RuntimeError: 如果尝试重新生成已存在的ID
        """
        if self.trajectory_id is None:
            # 使用轨迹内容的哈希作为唯一标识
            # 注意：生成ID时不包含parent_trajectories，因为血缘信息不应该影响轨迹的唯一标识
            import hashlib
            id_data = {
                "question_id": self.question_id,
                "iteration_round": self._iteration_round,
                "trajs": self.trajs
            }
            traj_str = json.dumps(id_data, sort_keys=True)
            self.trajectory_id = hashlib.md5(traj_str.encode()).hexdigest()
            
            # 生成ID后立即锁定轨迹
            self._locked = True
            self.logger.debug(f"Generated and locked trajectory ID: {self.trajectory_id}")
        elif not self._locked:
            # 如果ID已存在但未锁定（例如从文件加载的情况），则锁定它
            self._locked = True
            self.logger.debug(f"Locked existing trajectory ID: {self.trajectory_id}")
            
        return self.trajectory_id
    
    def to_json(self) -> Dict[str, Any]:
        """
        转换为JSON格式
        
        Returns:
            包含question_id、iteration_round、trajs和parent_trajectories的字典
        """
        return {
            "question_id": self.question_id,
            "iteration_round": self._iteration_round,
            "trajs": self.trajs,
            "parent_trajectories": self.parent_trajectories
        }
    
    @classmethod
    def from_json(cls, data: Union[str, Dict[str, Any], Path]) -> 'Trajectory':
        """
        从JSON数据创建轨迹实例
        
        Args:
            data: JSON字符串、字典或文件路径
            
        Returns:
            Trajectory实例
        """
        if isinstance(data, (str, Path)):
            # 如果是路径，读取文件
            if isinstance(data, Path) or Path(data).exists():
                with open(data, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
            else:
                # 如果是JSON字符串
                json_data = json.loads(data)
        else:
            json_data = data
            
        return cls(
            question_id=json_data["question_id"],
            trajs=json_data.get("trajs", []),
            iteration_round=json_data.get("iteration_round", 0),
            parent_trajectories=json_data.get("parent_trajectories", [])
        )
    
    def save_to_file(self, filepath: Union[str, Path]) -> None:
        """
        保存轨迹到文件
        
        Args:
            filepath: 保存路径
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_json(), f, ensure_ascii=False, indent=2)
            
    def to_jsonl_str(self) -> str:
        """
        转换为JSONL格式字符串（每行一个message）
        
        Returns:
            JSONL格式字符串
        """
        lines = []
                
        for message in self.trajs:
            lines.append(json.dumps(message, ensure_ascii=False))
            
        return '\n'.join(lines)
    
    def __str__(self) -> str:
        """
        字符串表示，使用JSONL格式
        
        Returns:
            JSONL格式字符串
        """
        return self.to_jsonl_str()
    
    def __len__(self) -> int:
        """
        获取轨迹长度（token数量）
        使用共享的Qwen3 tokenizer的apply_chat_template计算
        
        Returns:
            token数量
        """
        if not self.trajs:
            return 0
        
        # 获取共享的tokenizer
        tokenizer = self._get_shared_tokenizer()
        
        if tokenizer is None:
            # 如果没有tokenizer，使用粗略估算（4个字符约等于1个token）
            total_chars = sum(
                len(json.dumps(msg, ensure_ascii=False)) 
                for msg in self.trajs
            )
            return total_chars // 4
        
        try:
            # 使用tokenizer计算实际token数
            # 将trajs转换为适合chat template的格式
            messages = []
            for msg in self.trajs:
                formatted_msg = {"role": msg["role"]}
                
                # 处理content
                if isinstance(msg["content"], str):
                    formatted_msg["content"] = msg["content"]
                else:
                    # 如果是结构化内容，转为字符串
                    formatted_msg["content"] = json.dumps(msg["content"], ensure_ascii=False)
                
                messages.append(formatted_msg)
            
            # 应用chat template并计算token数
            text = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            tokens = tokenizer.encode(text)
            return len(tokens)
            
        except Exception as e:
            self.logger.warning(f"计算token数失败，使用估算: {e}")
            # 降级到估算方法
            total_chars = sum(
                len(json.dumps(msg, ensure_ascii=False)) 
                for msg in self.trajs
            )
            return total_chars // 4
    
    def get_messages_for_llm(self) -> List[Dict[str, Any]]:
        """
        获取适合传给LLM的messages格式
        
        Returns:
            OpenAI格式的messages列表
        """
        return self.trajs.copy()
    
    def extract_answer(self) -> Optional[str]:
        """
        从轨迹中提取答案
        
        Returns:
            提取的答案，如果未找到则返回None
        """
        # 从最后的assistant消息中查找答案
        for msg in reversed(self.trajs):
            if msg.get("role") == "assistant":
                content = msg.get("content", "")
                
                # 优先查找 Answer: 格式
                if "Answer:" in content:
                    # 提取 Answer: 后面的内容
                    answer = content.split("Answer:")[1].strip()
                    # 获取第一行（去掉换行后的内容）
                    answer = answer.split('\n')[0].strip()
                    if answer:
                        return answer
                
                # 备用：查找其他答案模式
                for marker in ["答案是", "答案:", "答案为", "answer:", "The answer is"]:
                    if marker in content:
                        answer = content.split(marker)[1].strip()
                        # 获取第一行或第一个句子
                        answer = answer.split('\n')[0].split('。')[0].split('.')[0].strip()
                        if answer:
                            return answer
                
                # 如果是简短回复（可能就是答案）
                if len(content) < 100 and not any(x in content.lower() for x in ["我", "i need", "let me", "to find"]):
                    return content.strip()
        
        return None
    
    def clear(self) -> None:
        """
        清空轨迹
        
        Raises:
            RuntimeError: 如果轨迹已锁定
        """
        self._check_locked()
        self.trajs = []
        self.logger.debug(f"Cleared trajectory {self.question_id}")
