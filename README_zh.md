<div align="center">
<img src="BandAI.png" alt="Logo" width="400">
</div>

<h1 align="center">SamplingEvolve: Test-Time Scaling through Experience-Guided Trajectory Evolution</h1>

<div align="center">
<a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/license-Apache%202-blue" alt="license"></a>
<a href="https://bytedancebandai.notion.site/samplingevolve-cn"><img src=https://img.shields.io/badge/Notion-222?&logo=notion&labelColor=000000></a>
<a href="README.md"><img src=https://img.shields.io/badge/README-English-lightblue></a>
</div>

<h5 align="center"> If you like our project, please give us a star ⭐ on GitHub for the latest update.</h5>

## 概述

SamplingEvolve 将推理阶段从独立随机采样变为以持久化轨迹池、可验证反馈与多轮演化器为核心的经验驱动轨迹演化，通过把评估反馈外化为可组合的“自然语言软梯度”来提升采样多样性与发现能力，从而在 GAIA 和 BrowseComp 上显著超越传统 Pass@N。

## 理论背景

### 可验证奖励强化学习（RLVR）

在大模型的发展中，**Scaling Law** 一直是主旋律：更大的参数、更丰富的数据与更强的算力往往意味着更好的性能。但当模型参数和数据量的 Scaling 路线遭遇边际效益递减时，研究的重心开始转向 **Test-Time Scaling**——在推理阶段通过更长、更结构化的思考与工具链，挖掘模型在现有参数量下的潜力。

**可验证奖励强化学习（RLVR）**是这一方向的代表范式，借助可规则校验的奖励和困难的提示，引导模型在采样时展开深入推理，从而解决更加困难的题目，这种Scaling表现为在RL过程中回复长度的自然增长。在这个过程中，有三个关键要素：**鲁棒的Reward可以持续指导模型的优化**、**极其困难的题目激发模型深度思考的行为**、**采样到推导出正确答案的模型轨迹**。

#### RLVR 的特征与局限
然而，RLVR 在实践中存在以下几个问题，导致轨迹的采样多样性不足，最终导致采样到正确答案的效率变低：

1. 模型仅在单次采样的轨迹内进行反思，但过程中的尝试缺少来自轨迹外部的反馈，模型难以针对性地修改错误步骤或尝试全新的思路。
2. 采样到模型轨迹得到反馈后作为梯度进行参数化，没有显式存储以及经验复用。下次采样时模型也无法保证差异化。
3. RL 的过程中容易出现熵塌缩，随着训练进行，模型多次采样的轨迹会逐渐收敛变得一致。

更现实的工程问题在于，当一批任务上策略模型初始得分很低时，系统很难在早期采到高质量样本，优化进展缓慢甚至停滞，迫使我们依赖人工标注或强模型蒸馏的 SFT 冷启，以便提高早期命中的概率。而这种解法非常受限于人类的能力或者强模型的能力。

于是问题被自然地重述为：**如何更高效地采到正确的解题轨迹**？

### SamplingEvolve

我们提出 **SamplingEvolve**，将推理从“单次独立采样”重构为“经验驱动的轨迹间演化系统”。直观来说，这个系统把模型的历史轨迹和获取到的评估反馈持久化存储，并利用这些外化经验驱动模型在采样阶段进行不限轮次的演化。

与传统的：

$$x \sim P_\theta(x)$$

不同，SamplingEvolve 显式地引入历史经验与反馈，使得采样分布变成：

$$x \sim P_\theta\!\big(x \mid \mathcal{Y}, R\big)$$

其中 $\mathcal{Y}$ 是可复用的成功/失败示例集合，R 是由评估器给出的反馈。在演化过程中，新生成的轨迹可以读取历史轨迹的解题思路与正确性反馈，以便针对常见错误模式进行纠偏并对既有思路开展差异化探索。这种变化增加了轨迹采样的多样性和性能上限，经验不再“锁”在权重里，而是以显式可追踪的形式存在。

### 系统架构

系统由三个角色协同：**演化引擎** 负责多轮迭代与并行调度；**轨迹池** 持久化所有历史轨迹、反馈与血缘信息，确保经验可复用且可溯源；**演化器** 选取多条轨迹并总结每条轨迹的思路，引导模型基于过往反馈生成新的轨迹。每条轨迹都会记录完整的对话消息、工具调用序列以及父轨迹 ID，逐步形成一棵清晰的演化树。

### 关键特性

- **轨迹演化**：跨多次迭代记录和演化解决方案尝试
- **轨迹反馈持久化**：持久化所有历史轨迹、反馈与血缘信息，确保经验可复用且可溯源
- **工具集成**：支持网络搜索和LinkReader、LinkSummary工具进行信息收集
- **全面日志记录**：详细的日志系统用于跟踪实验和调试

## 演化流程

流程上只进行最简单的设计以保证两个关键点**采样多样性**和**迭代演化**：

- **第 1 轮**为初始生成，对每个问题产生若干候选并写入轨迹池；
- **第 2 到 N 轮**为演化阶段，针对未通过的问题，从轨迹池抽取失败样例，由演化器生成新解，再经评估器（LLM-Judge）打分并写回反馈。

演化引擎据此调度下一轮。

## 实验结果

### GAIA-Text 演化结果

| 轮次 | **1** | **2** | **3** | **4** | **5** | **6** | **7** | **8** | **9** | **10** | **11** | **12** | **13** | **14** | **15** | **16** | **17** | **18** | **19** | **20** | **Overall** |
|------|-------|-------|-------|-------|-------|-------|-------|-------|-------|--------|--------|--------|--------|--------|--------|--------|--------|--------|--------|--------|-------------|
| **正确问题数** | 33 | 17 | 7 | 1 | 2 | 4 | 1 | 1 | 1 | 0 | 2 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 70 |
| **累计正确问题数** | 33 | 50 | 57 | 58 | 60 | 64 | 65 | 66 | 67 | 67 | 69 | 69 | 69 | 69 | 70 | 70 | 70 | 70 | 70 | 70 | 70 |
| **总轨迹数** | 81 | 96 | 93 | 96 | 113 | 105 | 85 | 80 | 74 | 70 | 70 | 60 | 60 | 60 | 60 | 55 | 55 | 55 | 55 | 55 | 1478 |
| **累计准确率** | 40.74% | 61.73% | 70.37% | 71.60% | 74.07% | 79.01% | 80.25% | 81.48% | 82.72% | 82.72% | 85.19% | 85.19% | 85.19% | 85.19% | 86.42% | 86.42% | 86.42% | 86.42% | 86.42% | 86.42% | 86.42% |

### BrowseComp 演化结果

| 轮次 | **1** | **2** | **3** | **4** | **5** | **6** | **7** | **8** | **9** | **10** | **Overall** |
|------|-------|-------|-------|-------|-------|-------|-------|-------|-------|--------|-------------|
| **正确问题数** | 8 | 5 | 4 | 6 | 5 | 5 | 4 | 4 | 1 | 1 | 43 |
| **累计正确问题数** | 8 | 13 | 17 | 23 | 28 | 33 | 37 | 41 | 42 | 43 | 43 |
| **总轨迹数** | 100 | 183 | 260 | 321 | 385 | 360 | 335 | 315 | 294 | 290 | 2843 |
| **累积准确率** | 8.00% | 13.00% | 17.00% | 23.00% | 28.00% | 33.00% | 37.00% | 41.00% | 42.00% | 43.00% | 43.00% |

### 关键洞察

在 GAIA 无外部文件依赖的纯文本集合与 BrowseComp 前100题上，我们分别设定了20轮和10轮的演化周期。以 Pass@N 作为对比基线，对于同一个题目，我们保证 N = { 该题目的总演化轨迹数 }。从结果来看，我们观察到两类值得强调的现象。

第一，**早期轮次即收益显著**：在 GAIA 上，仅三轮演化的累积准确率便达 **70.37%**，已经超过 Pass@N **的 62.96%**；继续演化后，最终可达 **86.42%（+23.46%）**。在 BrowseComp 上，最高成绩为 **43.00%**。

第二，**长期发现能力更强**：在 GAIA 上，即使进行到第 15 轮仍有新增命中的题目，体现了演化树扩张下的持续挖掘能力。

### 对比分析

> 需要明确的是，这些演化分数**模拟的是训练集/已知答案的题目上的效果**，用以评估方法在公认高难基准上的**采样多样性与答案发现能力**。实验中使用了基于 Groundtruth 的 LLM-Judge 来判断"轨迹是否正确"，因此我们的流程为演化提供了清晰的反馈信号（模型不会直接看到Groundtruth，仅可见过往轨迹的正确性）。在这种设置下与采用不同评测流程的方法进行**数值对比并不严格可比**，解读时应保持审慎。


### 直接应用：替换数据构建中的 Pass@N

在训练数据构建，尤其是 **Reject Sampling/RL** 环节，SamplingEvolve 可以作为**候选生成的新默认采样逻辑**。用演化得到的轨迹替代传统 Pass@N 的独立采样，能够挖掘到更多、更困难的高价值样本，使数据利用率更高、性能上限更高。从这个角度看，SamplingEvolve 让数据采集本身变成一种**持续演化的采样**：不修改权重，也能推动能力边界外移。经过了Reject Sampling/RL后的模型可以重新作为演化系统里的演化模型，进一步提升演化效果，从而实现双重的迭代提升。

## 架构

```
SamplingEvolve/
├── *.zip                   # 演化结果
├── core/                    # 核心组件
│   ├── evolution_engine.py  # 主演化引擎
│   ├── trajectory.py        # 用于管理解决方案尝试的轨迹类
│   ├── trajectory_pool.py   # 管理多个轨迹的池
│   ├── traj_generator.py    # 使用 LLM 的轨迹生成器
│   ├── traj_analyzer.py     # 用于提取洞察的轨迹分析器
│   ├── llm_client.py        # 用于 API 调用的 LLM 客户端
│   └── bon_evaluator.py     # Pass@N 评估
├── operators/               # 演化算子
│   ├── base.py             # 基本算子类
│   ├── icl.py              # 上下文学习算子
│   └── refine.py           # 精化算子
├── dataset/                 # 数据集迭代器
│   ├── base.py             # 基本数据集迭代器
│   ├── gaia_iterator.py    # GAIA 数据集迭代器
│   └── bc_iterator.py      # BrowseComp 数据集迭代器
├── utils/                   # 实用函数
│   └── tools.py            # 网络搜索和链接阅读工具
└── log/                     # 日志系统
    └── logger.py           # 全局日志配置
```

## 安装

### 前置条件

- Python 3.11 或更高版本
- 支持CUDA的GPU（可选，用于更快的分词）

### 设置

1. 克隆仓库：
```bash
git clone https://github.com/yourusername/SamplingEvolve.git
cd SamplingEvolve
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 配置环境变量：
在项目根目录创建 `.env` 文件，包含以下变量：
```env
# Azure OpenAI 配置
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_ENDPOINT=your_endpoint_here
AZURE_OPENAI_API_VERSION=2024-03-01-preview
MODEL_NAME=gemini-2.5-pro

# 工具配置
SEARCH_API_URL=your_search_api_url
```

## 使用方法

### 基本演化运行

```python
from core.evolution_engine import EvolutionEngine

# 初始化演化引擎
engine = EvolutionEngine(
    data_cfg={
        "dataset_name": "GAIA",  # 或 "BC" 用于 BrowseComp
        "data_path": "/path/to/your/dataset.parquet",
    },
    max_rounds=5,                    # 最大演化轮数
    max_trajectories_per_round=5,    # 每轮最大轨迹数
    icl_sample_size=3,               # ICL 示例数量
    output_dir="results/experiment1"
)

# 在100个问题上运行演化
results = engine.run(num_questions=100)
```

### Pass@N 评估

```python
from core.bon_evaluator import BestOfNEvaluator

# 初始化 BoN 评估器
evaluator = BestOfNEvaluator(
    data_cfg={
        "dataset_name": "GAIA",
        "data_path": "/path/to/dataset.parquet",
    },
    n_samples=5,  # 每个问题的样本数
    output_dir="results/bon_evaluation"
)

# 运行评估
results = evaluator.run(num_questions=50)
```

### 使用独立组件

#### 轨迹生成
```python
from core.traj_generator import TrajGenerator

generator = TrajGenerator()
trajectory = generator.generate(
    prompt="法国的首都是什么？",
    question_id="q1",
    max_turns=10
)
```

#### 轨迹分析
```python
from core.traj_analyzer import TrajAnalyzer

analyzer = TrajAnalyzer()
analysis = analyzer.analyze(
    trajectory=trajectory,
    analysis_prompt="总结解决方案方法"
)
```

## 输出

结果保存在指定的输出目录中：
- `pool.json`：包含所有尝试的完整轨迹池
- 独立轨迹文件：`{question_id}_{hash}.json`
- 演化统计和日志


## 未来方向

本工作的核心在于放弃"单一模型产出采样轨迹"的固有思维，转而以采样系统来体系化地扩展多样性。现阶段实现仍较初级：参考轨迹的选取基本随机，尚未识别并加权高潜分支；轨迹的演化方向主要依赖模型自身的纠偏与差异化本能，缺乏可复用的结构化设计。为此，后续将从以下两条线并进：

- 分支选择与资源分配：引入分支潜力评估与自适应加权，将算力优先倾斜给有望产生新解的谱系，而非均匀/随机抽样。
- 演化方向的先验与启发式：参考 Alpha Evolve 等工作，注入方向差异化的先验设计（如解题模式、工具使用率的差异化），并结合启发式的多样性奖励，系统化地扩大解法族而不是仅靠模型的"自然分化"。

目标是把当前的经验驱动升级为可度量、可控的演化策略：既能稳定产出差异化高质量轨迹，又能在资源受限下持续定位和实现关键突破。

## 总结

SamplingEvolve 将 Test-Time Scaling 从「单次独立采样轨迹」转变为「经验驱动的轨迹间演化」流程：通过显式记录与管理历史轨迹及评估结果，利用可复用示例和反馈重构轨迹生成任务，并将反馈外化为可组合的自然语言"软梯度"以指导迭代，从而在轨迹生成阶段实现对解题能力的持续提升。实验表明，在 GAIA文本集合上仅三轮演化的累积准确率已达 70.37%、超过 Pass@N 的 62.96%，继续演化后最终达到 **86.42%（+23.46%）**，在 BrowseComp 上最高为 **43.00%**，且在演化后期仍有新题目被攻克，验证了演化树扩张下的持续发现能力。我们将公开完整代码与演化结果，以促进可复现研究并推动基于轨迹演化的 Test-Time Scaling 成为下一代模型能力提升的重要路径。

## 引用

```bibtex
@misc{Li2025SamplingEvolve,
  author       = {Minghao Li and Ying Zeng and Cong Ma and Siyao Song and Kai Jia},
  title        = {SamplingEvolve: Test-Time Scaling through Experience-Guided Trajectory Evolution},
  year         = {2025},
  howpublished = {\url{https://bytedancebandai.notion.site/samplingevolve-en}},
  note         = {Blog post. Accessed: 2025-09-16}
}
```