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
轨迹演化引擎，负责管理和执行轨迹的迭代演化
"""
import random
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os

from dataset import GAIAIterator, BCIterator
from core.trajectory_pool import TrajectoryPool
from core.trajectory import Trajectory
from core.traj_generator import TrajGenerator
from operators import RefineOperator, ICLOperator
from log import setup_logger

# 全局变量控制并行数
N_WORKERS = int(os.getenv('N_WORKERS', 4))

DATASET_ITERATORS = {
    "GAIA": GAIAIterator,
    "BC": BCIterator,
}

class EvolutionEngine:
    """轨迹演化引擎"""
    
    def __init__(
        self,
        data_cfg: Dict[str, Any] = {
            "dataset_name": "GAIA",
            "data_path": "[GAIA DATA PATH]",
        },
        max_rounds: int = 5,
        max_trajectories_per_round: int = 5,
        icl_sample_size: int = 3,
        output_dir: str = "data/results"
    ):
        """
        初始化演化引擎
        
        Args:
            data_cfg: 数据配置
            max_rounds: 最大迭代轮数
            max_trajectories_per_round: 每轮最大演化轨迹数
            icl_sample_size: ICL策略采样数量
            output_dir: 输出目录
        """
        self.logger = setup_logger(self.__class__.__name__)
        
        # 配置参数
        self.max_rounds = max_rounds
        self.max_trajectories_per_round = max_trajectories_per_round
        self.icl_sample_size = icl_sample_size
        self.output_dir = output_dir
        # 初始化组件
        
        self.dataset_iterator = DATASET_ITERATORS[data_cfg["dataset_name"]](data_cfg["data_path"])

        self.trajectory_pool = TrajectoryPool(output_dir)
        self.traj_generator = TrajGenerator()
        self.refine_operator = RefineOperator()
        self.icl_operator = ICLOperator()
        
        # 统计信息
        self.stats = defaultdict(lambda: defaultdict(int))
        
        self.logger.info(f"演化引擎初始化完成: max_rounds={max_rounds}, max_traj/round={max_trajectories_per_round}")

    
    def evaluate_trajectory(self, question_id: str, trajectory: Trajectory) -> bool:
        """
        评估轨迹是否正确
        
        Args:
            question_id: 问题ID
            trajectory: 轨迹对象
            
        Returns:
            是否正确
        """
        answer = trajectory.extract_answer()
        if answer is None:
            self.logger.warning(f"无法从轨迹中提取答案: {question_id}")
            return False
        
        is_correct = self.dataset_iterator.check_answer(question_id, answer)
        self.logger.info(f"问题 {question_id} 的答案 '{answer}' {'正确' if is_correct else '错误'}")
        return is_correct
    
    def _generate_and_evaluate_single(self, question_id: str, question_text: str) -> Optional[Tuple[Trajectory, bool]]:
        """
        生成并评估单个问题的轨迹
        
        Args:
            question_id: 问题ID
            question_text: 问题文本
            
        Returns:
            (轨迹, 是否正确) 元组，如果失败返回None
        """
        try:
            # 生成轨迹（需要先设置好所有属性，因为生成ID后就不能修改了）
            trajectory = self.traj_generator.generate(
                prompt=question_text,
                question_id=question_id,
            )
            
            # 设置轮数（必须在生成ID之前设置）
            trajectory.iteration_round = 1
            
            # 评估轨迹
            is_correct = self.evaluate_trajectory(question_id, trajectory)
            
            return (trajectory, is_correct)
            
        except Exception as e:
            self.logger.error(f"生成问题 {question_id} 的轨迹失败: {e}")
            return None
    
    def generate_first_round(self, questions: List[Tuple[str, str]]) -> Dict[str, List[Trajectory]]:
        """
        第一轮：并行生成轨迹
        
        Args:
            questions: (question_id, question_text) 列表
            
        Returns:
            每个问题的轨迹列表
        """
        self.logger.info(f"开始第一轮演化: {len(questions)} 个问题，使用 {N_WORKERS} 个并行工作进程")
        round_trajectories = defaultdict(list)
        
        # 并行生成和评估所有轨迹
        with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
            # 提交所有任务
            future_to_question = {
                executor.submit(self._generate_and_evaluate_single, question_id, question_text): (question_id, question_text)
                for question_id, question_text in questions
            }
            
            # 收集结果并实时注册
            for future in future_to_question:
                question_id, question_text = future_to_question[future]
                try:
                    result = future.result()
                    if result is not None:
                        trajectory, is_correct = result
                        
                        # 实时注册轨迹
                        success = self.trajectory_pool.register(trajectory, is_correct, 1)  # iteration_round=1
                        if success:
                            round_trajectories[question_id].append(trajectory)
                            self.stats[1][question_id] = 1 if is_correct else 0
                            self.logger.info(f"问题 {question_id} 的初始轨迹生成并注册完成")
                        else:
                            self.logger.error(f"问题 {question_id} 的轨迹注册失败")
                except Exception as e:
                    self.logger.error(f"处理问题 {question_id} 的结果时失败: {e}")
        
        # 统计第一轮的正确率
        correct_count = sum(1 for qid in self.stats[1] if self.stats[1][qid] == 1)
        total_count = len(questions)
        self.logger.info(f"第一轮完成: 生成 {sum(len(trajs) for trajs in round_trajectories.values())} 个轨迹")
        self.logger.info(f"第一轮正确的题目: {correct_count}/{total_count} ({correct_count/total_count*100:.1f}%)")
        return round_trajectories
    
    def evolve_with_icl(self, question_id: str, question_text: str, round_num: int) -> Optional[Trajectory]:
        """
        使用ICL策略演化轨迹
        
        Args:
            question_id: 问题ID
            question_text: 问题文本
            round_num: 当前轮数
            
        Returns:
            新生成的轨迹，如果失败则返回None
        """
        try:
            # 获取该问题自己的示例轨迹（independent模式）
            example_trajectories = []
            for traj, feedback in self.trajectory_pool.get_trajectories(question_id):
                if feedback is not None:  # 只使用有反馈的轨迹
                    example_trajectories.append((traj, feedback))
            
            # 如果示例不足，返回None（将改用Refine策略）
            if len(example_trajectories) < self.icl_sample_size:
                self.logger.warning(f"ICL示例不足: {len(example_trajectories)} < {self.icl_sample_size}")
                return None
            
            # 随机采样示例
            sampled = random.sample(example_trajectories, min(self.icl_sample_size, len(example_trajectories)))
            
            # 使用ICL算子生成新轨迹
            new_trajectory = self.icl_operator.process(
                trajectories_with_feedback=sampled,
                original_question=question_text,
                question_id=question_id
            )
            
            if new_trajectory:
                new_trajectory.iteration_round = round_num
            
            return new_trajectory
            
        except Exception as e:
            self.logger.error(f"ICL演化失败: {e}")
            return None
    
    def evolve_with_refine(self, question_id: str, question_text: str, round_num: int) -> Optional[Trajectory]:
        """
        使用Refine策略演化轨迹
        
        Args:
            question_id: 问题ID
            question_text: 问题文本
            round_num: 当前轮数
            
        Returns:
            新生成的轨迹，如果失败则返回None
        """
        try:
            # 获取该问题的所有轨迹
            trajectories = self.trajectory_pool.get_trajectories(question_id)
            if not trajectories:
                self.logger.warning(f"问题 {question_id} 没有可用轨迹")
                return None
            
            # 随机选择一个轨迹进行优化
            trajectory, feedback = random.choice(trajectories)
            
            # 使用Refine算子生成新轨迹
            new_trajectory = self.refine_operator.process(
                trajectory=trajectory,
                feedback=feedback,
                original_question=question_text,
                question_id=question_id
            )
            
            if new_trajectory:
                new_trajectory.iteration_round = round_num
            
            return new_trajectory
            
        except Exception as e:
            self.logger.error(f"Refine演化失败: {e}")
            return None
    
    def _evolve_single_question(self, question_id: str, question_text: str, round_num: int) -> List[Tuple[Trajectory, bool, int]]:
        """
        对单个问题执行演化，生成多个轨迹
        
        Args:
            question_id: 问题ID
            question_text: 问题文本
            round_num: 当前轮数
            
        Returns:
            生成的轨迹列表，每个元素为 (trajectory, is_correct, iteration_round) 元组
        """
        results = []
        try:
            for _ in range(min(self.max_trajectories_per_round, round_num)):
                # 随机选择演化策略
                if random.random() < 0.5:
                    # 尝试ICL
                    new_traj = self.evolve_with_icl(question_id, question_text, round_num)
                    if new_traj is None:
                        # ICL失败，改用Refine
                        new_traj = self.evolve_with_refine(question_id, question_text, round_num)
                else:
                    # 直接使用Refine
                    new_traj = self.evolve_with_refine(question_id, question_text, round_num)
                
                if new_traj:
                    # 评估轨迹
                    is_correct = self.evaluate_trajectory(question_id, new_traj)
                    results.append((new_traj, is_correct, round_num))
                    
                    self.logger.debug(f"问题 {question_id} 生成新轨迹，结果: {'正确' if is_correct else '错误'}")
                    
        except Exception as e:
            self.logger.error(f"演化问题 {question_id} 时失败: {e}")
        
        return results

    def evolve_round(self, round_num: int, questions: List[Tuple[str, str]]) -> Dict[str, List[Trajectory]]:
        """
        执行一轮演化（并行处理）
        
        Args:
            round_num: 轮数（从2开始）
            questions: (question_id, question_text) 列表
            
        Returns:
            每个问题的新轨迹列表
        """
        self.logger.info(f"开始第 {round_num} 轮演化")
        round_trajectories = defaultdict(list)
        
        # 统计已经有正确答案的题目
        questions_with_correct = set()
        for question_id, _ in questions:
            trajs = self.trajectory_pool.get_trajectories(question_id)
            if any(feedback for _, feedback in trajs):
                questions_with_correct.add(question_id)
        
        # 过滤出需要继续演化的题目
        questions_to_evolve = [(qid, qtext) for qid, qtext in questions if qid not in questions_with_correct]
        
        self.logger.info(f"已有正确答案的题目: {len(questions_with_correct)}/{len(questions)} ({len(questions_with_correct)/len(questions)*100:.1f}%)")
        self.logger.info(f"需要继续演化的题目: {len(questions_to_evolve)}，使用 {N_WORKERS} 个并行工作进程")
        
        # 并行演化所有问题
        with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
            # 提交所有任务
            future_to_question = {
                executor.submit(self._evolve_single_question, question_id, question_text, round_num): (question_id, question_text)
                for question_id, question_text in questions_to_evolve
            }
            
            # 收集结果并实时注册
            for future in future_to_question:
                question_id, question_text = future_to_question[future]
                try:
                    question_results = future.result()
                    if question_results:
                        # 实时注册每个轨迹
                        registered_count = 0
                        for trajectory, is_correct, _ in question_results:
                            success = self.trajectory_pool.register(trajectory, is_correct, round_num)
                            if success:
                                round_trajectories[question_id].append(trajectory)
                                if is_correct:
                                    self.stats[round_num][question_id] = 1
                                registered_count += 1
                            else:
                                self.logger.error(f"轨迹注册失败: {trajectory.get_trajectory_id()}")
                        
                        self.logger.info(f"问题 {question_id} 演化完成，生成并注册 {registered_count} 个轨迹")
                except Exception as e:
                    self.logger.error(f"处理问题 {question_id} 的演化结果时失败: {e}")
        
        # 统计截至当前轮的累计正确率
        cumulative_correct = 0
        for question_id, _ in questions:
            trajs = self.trajectory_pool.get_trajectories(question_id)
            if any(feedback for _, feedback in trajs):
                cumulative_correct += 1
        
        self.logger.info(f"第 {round_num} 轮完成: 生成 {sum(len(trajs) for trajs in round_trajectories.values())} 个轨迹")
        self.logger.info(f"累计正确的题目: {cumulative_correct}/{len(questions)} ({cumulative_correct/len(questions)*100:.1f}%)")
        return round_trajectories
    
    def run(self, num_questions: int = 10) -> Dict[str, Any]:
        """
        运行完整的演化流程
        
        Args:
            num_questions: 要处理的问题数量
            
        Returns:
            演化结果统计
        """
        self.logger.info(f"开始演化流程: {num_questions} 个问题, {self.max_rounds} 轮")
        
        # 获取问题
        questions = self.dataset_iterator.get_questions(limit=num_questions)
        
        # 第一轮：直接生成
        round_1_trajectories = self.generate_first_round(questions)
        
        # 后续轮次：演化
        for round_num in range(2, self.max_rounds + 1):
            round_trajectories = self.evolve_round(round_num, questions)
        
        # 统计结果
        results = self.get_evolution_statistics()
        
        self.logger.info("演化流程完成")
        return results
    
    def get_evolution_statistics(self) -> Dict[str, Any]:
        """
        获取演化统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            "total_rounds": self.max_rounds,
            "total_questions": len(self.trajectory_pool.get_all_question_ids()),
            "total_trajectories": sum(len(trajs) for trajs in self.trajectory_pool.pool.values()),
            "rounds": {}
        }
        
        # 每轮统计
        for round_num in range(1, self.max_rounds + 1):
            round_stats = {
                "correct_questions": 0,
                "total_trajectories": 0,
                "accuracy": 0.0
            }
            
            for question_id in self.trajectory_pool.get_all_question_ids():
                round_trajs = self.trajectory_pool.get_trajectories_by_round(question_id, round_num)
                round_stats["total_trajectories"] += len(round_trajs)
                
                # 检查是否有正确的轨迹
                if any(feedback for _, feedback in round_trajs):
                    round_stats["correct_questions"] += 1
            
            if stats["total_questions"] > 0:
                round_stats["accuracy"] = round_stats["correct_questions"] / stats["total_questions"]
            
            stats["rounds"][round_num] = round_stats
        
        # 总体准确率（至少有一个正确轨迹的问题比例）
        correct_questions = 0
        for question_id in self.trajectory_pool.get_all_question_ids():
            trajs = self.trajectory_pool.get_trajectories(question_id)
            if any(feedback for _, feedback in trajs):
                correct_questions += 1
        
        stats["overall_accuracy"] = correct_questions / stats["total_questions"] if stats["total_questions"] > 0 else 0
        
        return stats


if __name__ == "__main__":
    # 测试演化引擎
    engine = EvolutionEngine(
        data_cfg={
            "dataset_name": "BC",
            "data_path": "[BC DATA PATH]",
        },
        max_rounds=40,
        max_trajectories_per_round=5,
        icl_sample_size=3,
        output_dir="results/BC_Evolution_0912"
    )

    # engine = EvolutionEngine(
    #     data_cfg={
    #         "dataset_name": "GAIA",
    #         "data_path": "[GAIA DATA PATH]",
    #     },
    #     max_rounds=5,
    #     max_trajectories_per_round=5,
    #     icl_sample_size=3,
    #     output_dir="results/para_test"
    # )
    
    # 运行演化
    results = engine.run(num_questions=200)
    
    # 打印结果
    import json
    print(json.dumps(results, indent=2, ensure_ascii=False))
