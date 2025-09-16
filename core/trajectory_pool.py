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
轨迹池管理模块
管理轨迹目录下的所有轨迹和反馈信息
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
from .trajectory import Trajectory
from log.logger import get_logger
from tqdm import tqdm


class TrajectoryPool:
    """
    轨迹池类，管理所有轨迹和反馈信息
    """
    
    def __init__(self, trajectory_dir: str = "data/trajectories"):
        """
        初始化轨迹池
        
        Args:
            trajectory_dir: 轨迹存储目录
        """
        self.trajectory_dir = Path(trajectory_dir)
        self.trajectory_dir.mkdir(parents=True, exist_ok=True)
        
        # 存储轨迹和反馈信息
        # 结构: {question_id: [(trajectory, feedback), ...]}
        self.pool: Dict[str, List[Tuple[Trajectory, Optional[bool]]]] = defaultdict(list)
        
        self.logger = get_logger()
        
        # 同时加载轨迹和反馈信息
        self._load_pool()
    
    def _load_pool(self) -> None:
        """同时加载轨迹和反馈信息，保证数据一致性"""
        pool_file = self.trajectory_dir / "pool.json"
        
        if pool_file.exists():
            try:
                with open(pool_file, 'r', encoding='utf-8') as f:
                    pool_data = json.load(f)
                
                # 加载每个问题的轨迹和反馈
                for question_id, entries in tqdm(pool_data.items(), desc="Loading pool", total=len(pool_data), ncols=100):
                    for entry in entries:
                        # 每个entry包含轨迹文件路径和反馈
                        traj_file = self.trajectory_dir / entry['trajectory_file']
                        feedback = entry.get('feedback', None)
                        
                        if traj_file.exists():
                            try:
                                trajectory = Trajectory.from_json(traj_file)
                                self.pool[question_id].append((trajectory, feedback))
                                self.logger.debug(f"Loaded trajectory {traj_file.name} with feedback {feedback}")
                            except Exception as e:
                                self.logger.error(f"Failed to load trajectory from {traj_file}: {e}")
                        else:
                            self.logger.warning(f"Trajectory file {traj_file} not found")
                
                total_loaded = sum(len(trajs) for trajs in self.pool.values())
                self.logger.info(f"Loaded {total_loaded} trajectories from pool")
                
            except Exception as e:
                self.logger.error(f"Failed to load pool: {e}")
        else:
            self.logger.info("No pool.json found, starting with empty pool")
    

    def _save_pool(self) -> None:
        """保存整个池到文件，确保轨迹和反馈同步"""
        pool_file = self.trajectory_dir / "pool.json"
        
        try:
            pool_data = {}
            
            for question_id, trajectories in self.pool.items():
                pool_data[question_id] = []
                
                for trajectory, feedback in trajectories:
                    # 生成轨迹文件名
                    traj_hash = self._get_trajectory_hash(trajectory)
                    traj_filename = f"{question_id}_{traj_hash[:8]}.json"
                    traj_file = self.trajectory_dir / traj_filename
                    
                    # 保存轨迹文件
                    trajectory.save_to_file(traj_file)
                    
                    # 记录到池数据中
                    pool_data[question_id].append({
                        'trajectory_file': traj_filename,
                        'feedback': feedback,
                        'hash': traj_hash
                    })
            
            # 保存池文件
            with open(pool_file, 'w', encoding='utf-8') as f:
                json.dump(pool_data, f, ensure_ascii=False, indent=2)
            
            self.logger.debug(f"Saved pool to {pool_file}")
            
        except Exception as e:
            self.logger.error(f"Failed to save pool: {e}")
    
    def _get_trajectory_hash(self, trajectory: Trajectory) -> str:
        """
        获取轨迹的哈希值（用于唯一标识）
        
        Args:
            trajectory: 轨迹对象
            
        Returns:
            轨迹的哈希字符串
        """
        # 直接使用轨迹对象的ID方法
        return trajectory.get_trajectory_id()
    
    def register(self, trajectory: Trajectory, feedback: Optional[bool] = None, iteration_round: Optional[int] = None) -> bool:
        """
        注册轨迹和反馈到轨迹池
        
        Args:
            trajectory: 轨迹对象
            feedback: 反馈信息（True: 正确, False: 错误, None: 未知）
            iteration_round: 迭代轮数（如果提供，将更新轨迹的轮数）
            
        Returns:
            是否注册成功
        """
        try:
            question_id = trajectory.question_id
            
            # 如果提供了轮数，更新轨迹的轮数
            if iteration_round is not None:
                trajectory.iteration_round = iteration_round
            
            traj_hash = self._get_trajectory_hash(trajectory)
            
            # 检查是否已存在
            existing = False
            for i, (traj, old_feedback) in enumerate(self.pool[question_id]):
                if self._get_trajectory_hash(traj) == traj_hash:
                    # 更新反馈（仅当有新反馈时）
                    if feedback is not None:
                        self.pool[question_id][i] = (traj, feedback)
                        self.logger.info(f"Updated feedback for existing trajectory {question_id}: {old_feedback} -> {feedback}")
                    existing = True
                    break
            
            if not existing:
                # 添加新轨迹
                self.pool[question_id].append((trajectory, feedback))
                self.logger.info(f"Registered new trajectory for question {question_id} with feedback {feedback}")
            
            # 同时保存轨迹和反馈
            self._save_pool()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to register trajectory: {e}")
            return False
    
    def batch_register(self, trajectories_data: List[Tuple[Trajectory, Optional[bool], Optional[int]]]) -> bool:
        """
        批量注册轨迹和反馈到轨迹池
        
        Args:
            trajectories_data: 轨迹数据列表，每个元素为 (trajectory, feedback, iteration_round) 的元组
                - trajectory: 轨迹对象
                - feedback: 反馈信息（True: 正确, False: 错误, None: 未知）
                - iteration_round: 迭代轮数（如果提供，将更新轨迹的轮数）
                
        Returns:
            是否全部注册成功
        """
        try:
            all_success = True
            processed_count = 0
            updated_count = 0
            new_count = 0
            
            for trajectory, feedback, iteration_round in trajectories_data:
                try:
                    question_id = trajectory.question_id
                    
                    # 如果提供了轮数，更新轨迹的轮数
                    if iteration_round is not None:
                        trajectory.iteration_round = iteration_round
                    
                    traj_hash = self._get_trajectory_hash(trajectory)
                    
                    # 检查是否已存在
                    existing = False
                    for i, (traj, old_feedback) in enumerate(self.pool[question_id]):
                        if self._get_trajectory_hash(traj) == traj_hash:
                            # 更新反馈（仅当有新反馈时）
                            if feedback is not None:
                                self.pool[question_id][i] = (traj, feedback)
                                self.logger.debug(f"Updated feedback for existing trajectory {question_id}: {old_feedback} -> {feedback}")
                                updated_count += 1
                            existing = True
                            break
                    
                    if not existing:
                        # 添加新轨迹
                        self.pool[question_id].append((trajectory, feedback))
                        self.logger.debug(f"Added new trajectory for question {question_id} with feedback {feedback}")
                        new_count += 1
                    
                    processed_count += 1
                    
                except Exception as e:
                    self.logger.error(f"Failed to process trajectory {trajectory.question_id}: {e}")
                    all_success = False
            
            # 只在最后保存一次
            self._save_pool()
            
            self.logger.info(f"Batch register completed: {processed_count} trajectories processed, {new_count} new, {updated_count} updated")
            
            return all_success
            
        except Exception as e:
            self.logger.error(f"Failed to batch register trajectories: {e}")
            return False
    
    def get_trajectories(self, question_id: str) -> List[Tuple[Trajectory, Optional[bool]]]:
        """
        获取指定问题ID的所有轨迹和反馈
        
        Args:
            question_id: 问题ID
            
        Returns:
            轨迹和反馈的列表
        """
        return self.pool.get(question_id, [])
    
    def get_all_question_ids(self) -> List[str]:
        """
        获取所有问题ID
        
        Returns:
            问题ID列表
        """
        return list(self.pool.keys())
    
    def get_trajectories_by_round(self, question_id: str, iteration_round: int) -> List[Tuple[Trajectory, Optional[bool]]]:
        """
        获取指定问题和轮数的所有轨迹
        
        Args:
            question_id: 问题ID
            iteration_round: 迭代轮数
            
        Returns:
            轨迹和反馈的列表
        """
        result = []
        for traj, fb in self.pool.get(question_id, []):
            if traj.iteration_round == iteration_round:
                result.append((traj, fb))
        return result
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取轨迹池统计信息
        
        Returns:
            统计信息字典
        """
        total_trajectories = sum(len(trajs) for trajs in self.pool.values())
        
        # 统计反馈情况
        correct_count = 0
        incorrect_count = 0
        unknown_count = 0
        
        for trajectories in self.pool.values():
            for _, feedback in trajectories:
                if feedback is True:
                    correct_count += 1
                elif feedback is False:
                    incorrect_count += 1
                else:
                    unknown_count += 1
        
        return {
            "total_questions": len(self.pool),
            "total_trajectories": total_trajectories,
            "avg_trajectories_per_question": total_trajectories / len(self.pool) if self.pool else 0,
            "feedback_stats": {
                "correct": correct_count,
                "incorrect": incorrect_count,
                "unknown": unknown_count
            }
        }
    
    def get_trajectories_by_feedback(self, question_id: str, feedback: bool) -> List[Trajectory]:
        """
        获取指定问题ID和反馈类型的轨迹
        
        Args:
            question_id: 问题ID
            feedback: 反馈类型（True: 正确, False: 错误）
            
        Returns:
            符合条件的轨迹列表
        """
        trajectories = self.get_trajectories(question_id)
        return [traj for traj, fb in trajectories if fb == feedback]