#  Industrial Policy LLM Exploration
### 基于大语言模型的低效工业用地政策强度测度：技术探索

## 项目简介
本项目源于一项关于**低效工业用地政策强度测度**的实证研究。项目包含两条技术路线的探索：
1. **Research Track:** 基于 Qwen-14B 的 Prompt Engineering 方案（论文采纳）。
2. **Engineering Track:** 基于 Qwen3-8B + LoRA 的领域微调方案（工程探索）。

## 文件夹说明
* `01_lora_finetune_lab/`: 包含 Qwen-8B 的 LoRA 微调代码及训练日志。
  * `train_lora.py`: 经过清洗的训练脚本。
  * `training_log.png`: 训练 Loss 收敛曲线截图。

## 实验结果
在 LoRA 微调实验中，模型在特定指令集上成功收敛，证明了小参数模型在垂直领域的适配潜力。