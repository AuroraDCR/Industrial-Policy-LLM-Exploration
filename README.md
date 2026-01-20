# Industrial Policy LLM: Domain Adaptive Pre-training (DAPT)
### 基于 Qwen3-8B + LoRA 的工业用地政策领域微调实战
## 项目简介
本项目致力于解决通用大语言模型在**工业用地政策**垂直领域应用中存在的**“专业知识匮乏”**与**“公文风格不符”**问题。
通过 **领域自适应预训练 (Domain Adaptive Pre-training, DAPT)** 技术，基于 **Qwen/Qwen3-8B** 基座模型进行了 **LoRA** 微调，成功构建了一个具备政策续写能力与专业术语理解能力的“领域专家模型”。
> **核心目标**：消除通用模型生成政策文本时的“幻觉”现象，并对齐政府公文的严谨行文风格。---

## 技术方案: Engineering (LoRA Fine-tuning)
本项目采用 **LoRA (Low-Rank Adaptation)** 高效微调技术，在消费级显卡/Colab 环境下实现了对 8B 参数模型的知识注入。
### 1. 技术栈 (Tech Stack)
- **Base Model**: Qwen/Qwen3-8B (Base)
- **Method**: LoRA (Low-Rank Adaptation)
- **Training Objective**: Causal Language Modeling (CLM) / 续写任务
- **Data**: 真实的工业用地政策文本语料库 (清洗后)
### 2. 核心成果：A/B 对比测试 (Performance)
我们构建了专用的测试集，对比了 **基准模型 (Base)** 与 **微调模型 (Ours)** 在同一 Prompt 下的续写表现。测试维度主要包括核心定义、处置措施和公文结构。[Model Comparison](./01_lora_finetune_lab/performance_comparison.png)
---
## 文件夹说明 (Directory Structure)
* `README.md`: 项目说明文档
 01_lora_finetune_lab/ (Engineering Track)
*该文件夹包含基于 LoRA (Low-Rank Adaptation) 进行领域自适应微调 (DAPT) 的完整工程实现与测试结果。
 **核心代码 (Source Code)**
    * `train_lora.py`: 微调训练脚本。
    * `inference.py`: A/B 对比推理脚本。
 **实验结果 (Artifacts)**
    * `performance_comparison.png`: 效果对比截图。
    * `comprehensive_test_result.txt`: 完整测试日志。
    * `training_log.png`: 训练 Loss 收敛曲线图。
**模型权重 (Weights)**
    * `first_train_final/`: 保存微调后的 LoRA Adapter 权重及配置文件。