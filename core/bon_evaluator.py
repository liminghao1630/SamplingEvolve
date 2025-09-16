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
Best-of-N (BoN) 评估器
对一组题目独立采样N次，评估best-of-N的准确率
"""
import json
import os
from typing import List, Dict, Any, Tuple
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from dataset import GAIAIterator, BCIterator
from core.trajectory import Trajectory
from core.traj_generator import TrajGenerator
from log import setup_logger

# 全局变量控制并行数
N_WORKERS = int(os.getenv('N_WORKERS', 4))

DATASET_ITERATORS = {
    "GAIA": GAIAIterator,
    "BC": BCIterator,
}

class BestOfNEvaluator:
    """Best-of-N 评估器"""
    
    def __init__(
        self,
        data_cfg: Dict[str, Any] = {
            "dataset_name": "GAIA",
            "data_path": "[GAIA DATA PATH]",
        },
        n_samples: int = 5,
        output_dir: str = "results/bon_evaluation"
    ):
        """
        初始化BoN评估器
        
        Args:
            data_cfg: 数据配置
            n_samples: 每个问题的采样次数
            output_dir: 输出目录
        """
        self.logger = setup_logger(self.__class__.__name__)
        
        # 配置参数
        self.n_samples = n_samples
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化组件
        self.dataset_iterator = DATASET_ITERATORS[data_cfg["dataset_name"]](data_cfg["data_path"])
        self.traj_generator = TrajGenerator()
        
        # 统计信息
        self.results = defaultdict(list)  # {question_id: [(trajectory, is_correct), ...]}
        
        self.logger.info(f"BoN评估器初始化完成: N={n_samples}")
    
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
    
    def _generate_and_evaluate_sample(self, question_id: str, question_text: str, sample_idx: int) -> Tuple[Trajectory, bool, int]:
        """
        生成并评估单个采样
        
        Args:
            question_id: 问题ID
            question_text: 问题文本
            sample_idx: 采样索引
            
        Returns:
            (轨迹, 是否正确, 采样索引) 元组，如果失败返回None
        """
        try:
            # 生成轨迹
            trajectory = self.traj_generator.generate(
                prompt=question_text,
                question_id=question_id,
            )
            
            # 设置采样索引
            trajectory.iteration_round = -1
            
            # 评估轨迹
            is_correct = self.evaluate_trajectory(question_id, trajectory)
            
            # 保存轨迹到文件
            traj_id = trajectory.get_trajectory_id()
            traj_file = self.output_dir / f"{question_id}_sample{sample_idx+1}_{traj_id[:8]}.json"
            trajectory.save_to_file(traj_file)
            
            self.logger.debug(f"问题 {question_id} 采样 {sample_idx+1}: {'正确' if is_correct else '错误'}")
            
            return (trajectory, is_correct, sample_idx)
            
        except Exception as e:
            self.logger.error(f"问题 {question_id} 采样 {sample_idx+1} 失败: {e}")
            return None
    
    def sample_for_question(self, question_id: str, question_text: str) -> List[Tuple[Trajectory, bool]]:
        """
        对单个问题进行N次并行采样
        
        Args:
            question_id: 问题ID
            question_text: 问题文本
            
        Returns:
            轨迹和评估结果的列表
        """
        self.logger.info(f"开始对问题 {question_id} 进行 {self.n_samples} 次并行采样，使用 {N_WORKERS} 个并行工作进程")
        
        samples = []
        correct_count = 0
        
        # 并行生成所有采样
        with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
            # 提交所有任务
            futures = [
                executor.submit(self._generate_and_evaluate_sample, question_id, question_text, i)
                for i in range(self.n_samples)
            ]
            
            # 收集结果
            for i, future in enumerate(futures):
                try:
                    result = future.result()
                    if result is not None:
                        trajectory, is_correct, sample_idx = result
                        samples.append((trajectory, is_correct))
                        if is_correct:
                            correct_count += 1
                        self.logger.info(f"  采样 {sample_idx+1}/{self.n_samples}: {'正确' if is_correct else '错误'}")
                except Exception as e:
                    self.logger.error(f"处理采样 {i+1} 的结果时失败: {e}")
        
        self.logger.info(f"问题 {question_id} 完成: {correct_count}/{self.n_samples} 个正确")
        return samples
    
    def run(self, num_questions: int = 10) -> Dict[str, Any]:
        """
        运行BoN评估
        
        Args:
            num_questions: 要评估的问题数量
            
        Returns:
            评估结果统计
        """
        self.logger.info(f"开始BoN评估: {num_questions} 个问题, 每个问题 {self.n_samples} 次采样")
        
        # 获取问题
        questions = self.dataset_iterator.get_questions(limit=num_questions)
        
        # 对每个问题进行采样
        for question_id, question_text in questions:
            samples = self.sample_for_question(question_id, question_text)
            self.results[question_id] = samples
        
        # 计算统计结果
        stats = self.calculate_statistics()
        
        # 保存结果
        self.save_results(stats)
        
        self.logger.info("BoN评估完成")
        return stats
    
    def run_with_custom_samples(self, question_samples: Dict[str, int]) -> Dict[str, Any]:
        """
        使用自定义的采样次数运行BoN评估
        
        Args:
            question_samples: {question_id: sample_times} 字典，指定每个问题的采样次数
            
        Returns:
            评估结果统计
        """
        self.logger.info(f"开始自定义BoN评估: {len(question_samples)} 个问题")
        
        # 获取所有问题
        all_questions = {q[0]: q[1] for q in self.dataset_iterator.get_questions()}
        
        # 对每个指定的问题进行采样
        for question_id, n_samples in question_samples.items():
            if question_id not in all_questions:
                self.logger.warning(f"问题 {question_id} 不在数据集中，跳过")
                continue
            
            question_text = all_questions[question_id]
            self.logger.info(f"问题 {question_id}: 采样 {n_samples} 次")
            
            # 临时修改采样次数
            original_n_samples = self.n_samples
            self.n_samples = n_samples
            
            try:
                samples = self.sample_for_question(question_id, question_text)
                self.results[question_id] = samples
            finally:
                # 恢复原始采样次数
                self.n_samples = original_n_samples
        
        # 计算统计结果
        stats = self.calculate_statistics_custom(question_samples)
        
        # 保存结果
        self.save_results(stats)
        
        self.logger.info("自定义BoN评估完成")
        return stats
    
    def calculate_statistics(self) -> Dict[str, Any]:
        """
        计算BoN统计结果
        
        Returns:
            统计信息字典
        """
        stats = {
            "n_samples": self.n_samples,
            "total_questions": len(self.results),
            "total_trajectories": sum(len(samples) for samples in self.results.values()),
            "questions": {},
            "overall": {}
        }
        
        # 计算每个问题的统计
        questions_with_correct = 0
        all_correct_counts = []
        
        for question_id, samples in self.results.items():
            correct_count = sum(1 for _, is_correct in samples if is_correct)
            has_correct = correct_count > 0
            
            if has_correct:
                questions_with_correct += 1
            
            all_correct_counts.append(correct_count)
            
            stats["questions"][question_id] = {
                "total_samples": len(samples),
                "correct_samples": correct_count,
                "success_rate": correct_count / len(samples) if samples else 0,
                "has_correct": has_correct
            }
        
        # 计算整体统计
        stats["overall"] = {
            "bon_accuracy": questions_with_correct / len(self.results) if self.results else 0,
            "avg_correct_per_question": sum(all_correct_counts) / len(all_correct_counts) if all_correct_counts else 0,
            "questions_with_correct": questions_with_correct,
            "questions_without_correct": len(self.results) - questions_with_correct
        }
        
        # 按正确采样数分组统计
        correct_distribution = defaultdict(int)
        for count in all_correct_counts:
            correct_distribution[count] += 1
        
        stats["overall"]["correct_distribution"] = dict(correct_distribution)
        
        return stats
    
    def calculate_statistics_custom(self, question_samples: Dict[str, int]) -> Dict[str, Any]:
        """
        计算自定义采样次数的BoN统计结果
        
        Args:
            question_samples: {question_id: sample_times} 字典
            
        Returns:
            统计信息字典
        """
        stats = {
            "custom_samples": question_samples,
            "total_questions": len(self.results),
            "total_trajectories": sum(len(samples) for samples in self.results.values()),
            "questions": {},
            "overall": {},
            "by_sample_count": {}
        }
        
        # 计算每个问题的统计
        questions_with_correct = 0
        all_correct_counts = []
        
        # 按采样次数分组
        questions_by_n = defaultdict(list)
        
        for question_id, samples in self.results.items():
            correct_count = sum(1 for _, is_correct in samples if is_correct)
            has_correct = correct_count > 0
            n_samples = len(samples)
            
            if has_correct:
                questions_with_correct += 1
            
            all_correct_counts.append(correct_count)
            questions_by_n[n_samples].append((question_id, has_correct))
            
            stats["questions"][question_id] = {
                "total_samples": n_samples,
                "correct_samples": correct_count,
                "success_rate": correct_count / n_samples if samples else 0,
                "has_correct": has_correct
            }
        
        # 计算整体统计
        stats["overall"] = {
            "bon_accuracy": questions_with_correct / len(self.results) if self.results else 0,
            "avg_correct_per_question": sum(all_correct_counts) / len(all_correct_counts) if all_correct_counts else 0,
            "questions_with_correct": questions_with_correct,
            "questions_without_correct": len(self.results) - questions_with_correct
        }
        
        # 按采样次数分组统计
        for n_samples, questions in questions_by_n.items():
            correct_in_group = sum(1 for _, has_correct in questions if has_correct)
            total_in_group = len(questions)
            
            stats["by_sample_count"][f"best_of_{n_samples}"] = {
                "total_questions": total_in_group,
                "questions_with_correct": correct_in_group,
                "accuracy": correct_in_group / total_in_group if total_in_group > 0 else 0,
                "question_ids": [qid for qid, _ in questions]
            }
        
        return stats
    
    def save_results(self, stats: Dict[str, Any]) -> None:
        """
        保存评估结果
        
        Args:
            stats: 统计结果
        """
        # 保存统计结果
        stats_file = self.output_dir / "bon_statistics.json"
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        # 保存详细结果
        results_file = self.output_dir / "bon_results.json"
        results_data = {}
        
        for question_id, samples in self.results.items():
            results_data[question_id] = []
            for trajectory, is_correct in samples:
                results_data[question_id].append({
                    "trajectory_id": trajectory.get_trajectory_id(),
                    "sample_index": trajectory.iteration_round,
                    "is_correct": is_correct,
                    "answer": trajectory.extract_answer()
                })
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"结果已保存到 {self.output_dir}")
    
    def print_summary(self, stats: Dict[str, Any]) -> None:
        """
        打印评估摘要
        
        Args:
            stats: 统计结果
        """
        print("\n" + "="*60)
        print(f"Best-of-{self.n_samples} 评估结果")
        print("="*60)
        print(f"总问题数: {stats['total_questions']}")
        print(f"总轨迹数: {stats['total_trajectories']}")
        print(f"\nBoN准确率: {stats['overall']['bon_accuracy']:.2%} ({stats['overall']['questions_with_correct']}/{stats['total_questions']})")
        print(f"平均每题正确数: {stats['overall']['avg_correct_per_question']:.2f}")
        
        print("\n正确答案分布:")
        for correct_count, question_count in sorted(stats['overall']['correct_distribution'].items()):
            print(f"  {correct_count} 个正确: {question_count} 题")
        print("="*60)
    
    def print_custom_summary(self, stats: Dict[str, Any]) -> None:
        """
        打印自定义采样的评估摘要
        
        Args:
            stats: 统计结果
        """
        print("\n" + "="*70)
        print("自定义 Best-of-N 评估结果")
        print("="*70)
        print(f"总问题数: {stats['total_questions']}")
        print(f"总轨迹数: {stats['total_trajectories']}")
        print(f"\n整体BoN准确率: {stats['overall']['bon_accuracy']:.2%} ({stats['overall']['questions_with_correct']}/{stats['total_questions']})")
        print(f"平均每题正确数: {stats['overall']['avg_correct_per_question']:.2f}")
        
        # 按采样次数分组显示
        print("\n按采样次数分组的准确率:")
        for n_key in sorted(stats['by_sample_count'].keys(), key=lambda x: int(x.split('_')[-1])):
            group_stats = stats['by_sample_count'][n_key]
            print(f"\n{n_key}:")
            print(f"  问题数: {group_stats['total_questions']}")
            print(f"  准确率: {group_stats['accuracy']:.2%} ({group_stats['questions_with_correct']}/{group_stats['total_questions']})")
            
        print("="*70)


if __name__ == "__main__":
    # 使用GAIA进化结果的pool.json来测试BoN效果
    import json
    from pathlib import Path
    
    # 读取GAIA进化的pool.json
    pool_path = Path("results/GAIA_Evolution_0908_r20/pool.json")
    if not pool_path.exists():
        print(f"错误：找不到 {pool_path}")
        exit(1)
    
    with open(pool_path, 'r') as f:
        pool_data = json.load(f)
    
    # 构建question_id到采样次数的映射
    # 采样次数 = 该题目在进化过程中生成的轨迹总数
    question_samples = {}
    
    # 可以通过环境变量控制测试规模
    max_questions = len(pool_data.keys())
    
    count = 0
    for question_id, trajectories in pool_data.items():
        # 使用该题目的轨迹数量作为BoN的采样次数
        question_samples[question_id] = len(trajectories)
        count += 1
        if count >= max_questions:
            break
    
    print(f"从进化池中加载了 {len(question_samples)} 个题目")
    print(f"采样次数分布：")
    sample_counts = {}
    for qid, count in question_samples.items():
        sample_counts[count] = sample_counts.get(count, 0) + 1
    for count in sorted(sample_counts.keys()):
        print(f"  {count} 次采样: {sample_counts[count]} 题")
    
    # 创建BoN评估器（使用GAIA数据集）
    evaluator = BestOfNEvaluator(
        data_cfg={
            "dataset_name": "GAIA",
            "data_path": "[GAIA DATA PATH]",
        },
        n_samples=5,  # 默认值，但会被custom_samples覆盖
        output_dir="results/GAIA_0908_r20_BoN"
    )
    
    # 运行自定义采样次数的评估
    print(f"\n开始BoN评估，使用与进化相同的采样次数...")
    stats = evaluator.run_with_custom_samples(question_samples)
    
    # 打印结果
    evaluator.print_custom_summary(stats)
    
    # 对比进化的结果
    print("\n" + "="*70)
    print("进化 vs BoN 对比")
    print("="*70)
    
    # 统计进化的成功率
    evolution_correct = 0
    for question_id, trajectories in pool_data.items():
        # 检查是否有任何一个轨迹是正确的
        has_correct = any(traj.get('feedback', False) for traj in trajectories)
        if has_correct:
            evolution_correct += 1
    
    evolution_accuracy = evolution_correct / len(pool_data) if pool_data else 0
    bon_accuracy = stats['overall']['bon_accuracy']
    
    print(f"进化策略准确率: {evolution_accuracy:.2%} ({evolution_correct}/{len(pool_data)})")
    print(f"BoN策略准确率: {bon_accuracy:.2%} ({stats['overall']['questions_with_correct']}/{stats['total_questions']})")
    print(f"差异: {abs(evolution_accuracy - bon_accuracy):.2%}")
    
    # 保存对比结果
    comparison = {
        "evolution": {
            "total_questions": len(pool_data),
            "correct_questions": evolution_correct,
            "accuracy": evolution_accuracy,
            "total_trajectories": sum(len(trajs) for trajs in pool_data.values())
        },
        "bon": {
            "total_questions": stats['total_questions'],
            "correct_questions": stats['overall']['questions_with_correct'],
            "accuracy": bon_accuracy,
            "total_trajectories": stats['total_trajectories']
        },
        "comparison": {
            "accuracy_difference": evolution_accuracy - bon_accuracy,
            "same_total_trajectories": sum(len(trajs) for trajs in pool_data.values()) == stats['total_trajectories']
        }
    }
    
    comparison_file = Path(evaluator.output_dir) / "evolution_vs_bon_comparison.json"
    with open(comparison_file, 'w') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    
    print(f"\n对比结果已保存到: {comparison_file}")
