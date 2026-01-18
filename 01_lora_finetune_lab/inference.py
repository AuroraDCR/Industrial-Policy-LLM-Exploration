import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import os

# ================= 配置区域 =================
# 1. 基座模型 (必须与训练时一致)
BASE_MODEL_NAME = "Qwen/Qwen3-8B"

# 2. LoRA 权重路径 (相对路径)
# 请将你下载的 'first_train_final' 文件夹放在本脚本同级目录下
LORA_PATH = "./first_train_final"

# ===============================================

def run_comparison():
    print(f"正在初始化... (基座: {BASE_MODEL_NAME})")
    
    # 1. 检查 LoRA 文件是否存在 (防呆设计)
    if not os.path.exists(LORA_PATH):
        print(f"\n错误：在当前目录下找不到 '{LORA_PATH}' 文件夹！")
        print("提示：请从云盘下载训练好的模型文件夹，并重命名为 'first_train_final' 放在这里。")
        return

    # 2. 配置 4-bit 量化 (节省显存，与 Colab 保持一致)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    # 3. 加载基座模型
    print("正在加载基座模型...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            device_map="auto",
            quantization_config=bnb_config,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"基座模型加载失败: {e}")
        print("请检查网络连接或显存余量。")
        return

    # 定义通用生成函数
    def generate_response(model, prompt):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=150,     # 控制生成长度
            temperature=0.6,        # 创造力参数
            repetition_penalty=1.1, # 防重复
            do_sample=True
        )
        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 只返回生成的新内容，去掉 Prompt
        return full_text[len(prompt):].strip()

    # === 📝 设定测试考题 ===
    exam_questions = [
        {"title": "考题1：核心定义", "prompt": "本市对于低效工业用地的认定标准，原则上主要考核以下三个量化指标："},
        {"title": "考题2：处置措施", "prompt": "针对亩均效益评价为D类的企业，将实施以下差别化倒逼政策："},
        {"title": "考题3：管理闭环", "prompt": "实施工业用地全生命周期管理，主要涵盖以下核心环节："}
    ]

    # === Round 1: 基座模型测试 ===
    print("\n第一轮测试：基准模型 (Base Model)")
    base_answers = []
    for q in exam_questions:
        print(f"  - 正在回答: {q['title']}...")
        ans = generate_response(base_model, q['prompt'])
        base_answers.append(ans)

    # === Round 2: 挂载 LoRA ===
    print("\n正在挂载 LoRA 微调权重...")
    try:
        finetuned_model = PeftModel.from_pretrained(base_model, LORA_PATH)
        print("LoRA 挂载成功！模型已升级为‘政策专家’。")
    except Exception as e:
        print(f"LoRA 加载失败: {e}")
        return

    # === Round 3: 微调模型测试 ===
    print("\n第二轮测试：微调模型 (Fine-tuned)")
    lora_answers = []
    for q in exam_questions:
        print(f"  - 正在回答: {q['title']}...")
        ans = generate_response(finetuned_model, q['prompt'])
        lora_answers.append(ans)

    # === 打印最终对比报告 ===
    print("\n" + "="*60)
    print("工业用地政策模型：A/B 对比测试报告")
    print("="*60)
    
    for i, q in enumerate(exam_questions):
        print(f"\n【{q['title']}】")
        print(f"Prompt: {q['prompt']}")
        print("-" * 30)
        print(f"[基准模型]:\n{base_answers[i]}")
        print("-" * 15)
        print(f"[微调模型]:\n{lora_answers[i]}")
        print("="*60)

if __name__ == "__main__":
    run_comparison()