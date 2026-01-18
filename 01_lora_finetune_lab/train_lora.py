# 1. 安装必要的库 (针对 Colab 环境)
# qwen 通常需要较新的 transformers
#!pip install -U transformers>=4.37.0 peft accelerate bitsandbytes datasets
#!pip install -U pandas openpyxl # 处理 Excel 需要

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
import pandas as pd
import json
import re
import os

print("环境安装完毕，准备工作开始...")
# 2. 数据清洗与格式化
# 上传 Excel 文件
# from google.colab import files
# uploaded = files.upload()
filename = "traindatabase_final.xlsx" 

# 读取 Excel
df = pd.read_excel(filename)
df = df.dropna(subset=["内容"])
df = df.drop_duplicates(subset=["标题", "内容"])
df = df[["内容"]].rename(columns={"内容": "text"})

# 定义清洗函数
def clean_text(text):
    if not isinstance(text, str): return ""
    lines = text.strip().split('\n')
    cleaned_lines = []
    #你的清洗逻辑
    cleaned = "\n".join(lines)
    return cleaned.strip()

df["text"] = df["text"].apply(clean_text)

# 保存为 JSONL
jsonl_file = "train_corpus.jsonl"
with open(jsonl_file, "w", encoding="utf-8") as f:
    for record in df["text"]:
        if len(record) > 10: # 太短的数据不要
            f.write(json.dumps({"text": record}, ensure_ascii=False) + "\n")

print(f"数据处理完成，已保存为 {jsonl_file}")
# 3. 模型与 Tokenizer 加载
model_id = "Qwen/Qwen3-8B"

# 量化配置 (显存优化核心)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",      # 精度更高
    bnb_4bit_use_double_quant=True, # 再次压缩
    bnb_4bit_compute_dtype=torch.bfloat16 # A100 必备
)

# 加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
# Qwen 默认没有 pad_token，通常将 pad 指向 eos
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="flash_attention_2" # A100 必开，速度快一倍
)

# 启用梯度检查点 (省显存)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()

# LoRA 配置
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,
    r=16,             # 秩：8-16 适合知识注入
    lora_alpha=32,    # alpha 通常是 r 的 2 倍
    lora_dropout=0.1,
    # Qwen 的全线性层 (效果最好)
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
# 4. 数据集处理与训练

# 加载数据集
dataset = load_dataset("json", data_files=jsonl_file, split="train")

# Tokenizer 处理函数
def process_func(example):
    MAX_LENGTH = 2048

    instruction = example["text"] + tokenizer.eos_token # 手动追加结束符

    tokenized = tokenizer(
        instruction,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False # 后面由 DataCollator 动态 padding
    )
    return tokenized

tokenized_ds = dataset.map(process_func, remove_columns=dataset.column_names)

# 训练参数
args = TrainingArguments(
    output_dir="./qwen_policy_lora",
    per_device_train_batch_size=1,    # A100 单卡如果爆显存就设为 1
    gradient_accumulation_steps=8,    # 累积梯度，变相增大 batch size
    logging_steps=10,
    num_train_epochs=3,
    save_steps=100,
    learning_rate=1e-4,               # LoRA 学习率
    save_on_each_node=True,
    gradient_checkpointing=True,
    bf16=True,                # A100 开启 BF16 加速
    optim="paged_adamw_32bit"         # 为了省显存
)
# mlm=False 代表做 Causal Language Modeling (Next Token Prediction)
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_ds,
    data_collator=data_collator
)

# 开始训练
print("开始领域自适应预训练...")
trainer.train()

# 保存模型
trainer.save_model("./final_policy_model")
print("训练完成！适配器已保存。")