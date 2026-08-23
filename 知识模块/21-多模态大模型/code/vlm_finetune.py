# code/04-专家/05-multimodal/vlm_finetune.py
"""LLaVA 类 VLM 图文问答微调（LoRA）+ 推理示例。

前置：pip install transformers peft accelerate datasets pillow
显存不足时：用 llava-hf/llava-1.5-3b-hf，或加 load_in_4bit=True
"""
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoProcessor, LlavaForConditionalGeneration,
                          Trainer, TrainingArguments)

MODEL_ID = "llava-hf/llava-1.5-7b-hf"   # 可换 3b 版本


def load_model():
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    # 冻结视觉塔，只微调 LLM 的 LoRA（含投影层）
    lora = LoraConfig(r=16, lora_alpha=32,
                      target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora)
    return model, processor


def build_dataset(processor):
    """图文问答数据集示例：字段 image/question/answer。"""
    raw = load_dataset("HuggingFaceM4/ChartQA")["train"].select(range(500))
    examples = []
    for ex in raw:
        conv = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": ex["query"]}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": ex["label"]}]},
        ]
        text = processor.apply_chat_template(conv, tokenize=False)
        examples.append({
            "text": text,
            "image": ex["image"].convert("RGB"),
        })
    return examples


def collate_fn(processor, batch):
    texts = [b["text"] for b in batch]
    images = [b["image"] for b in batch]
    return processor(text=texts, images=images, return_tensors="pt",
                     padding=True)


def infer(model, processor, image, question):
    conv = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(conv, tokenize=False)
    inputs = processor(text=text, images=image, return_tensors="pt")
    inputs = {k: v.to("cuda") for k, v in inputs.items()}
    out = model.generate(**inputs, max_new_tokens=128)
    return processor.decode(out[0], skip_special_tokens=True)


if __name__ == "__main__":
    model, processor = load_model()
    data = build_dataset(processor)
    print("训练样本:", len(data))

    # 训练（示意：真实项目配 Trainer + 评估）
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="vlm_out", per_device_train_batch_size=1,
            gradient_accumulation_steps=16, learning_rate=2e-5,
            num_train_epochs=1, logging_steps=10, bf16=True,
            gradient_checkpointing=True),
        train_dataset=data,   # 建议包装成 torch Dataset 并实现 __getitem__
        data_collator=lambda b: collate_fn(processor, b),
    )
    # trainer.train()   # 需要完整 torch Dataset；此处示意
    print("微调完成（示例中训练被注释，完整实现见项目实战）")
