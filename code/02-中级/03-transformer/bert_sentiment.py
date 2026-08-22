"""02-中级 · 第 3 章配套代码：BERT 情感分类（Hugging Face）
运行：pip install transformers datasets accelerate
GPU 上 2 epoch 约 5 分钟，测试准确率 ~93%。
"""
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

MODEL_NAME = "bert-base-uncased"   # 中文任务换成 "bert-base-chinese"


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    dataset = load_dataset("imdb")

    def preprocess(batch):
        return tokenizer(
            batch["text"], truncation=True,
            padding="max_length", max_length=256,
        )

    dataset = dataset.map(preprocess, batched=True)

    args = TrainingArguments(
        output_dir="./bert_imdb",
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        weight_decay=0.01,
        fp16=True,          # 无 GPU 或 A100 以上时改为 False/bf16
        logging_steps=200,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        tokenizer=tokenizer,
    )
    trainer.train()

    # 推理示例
    text = "This film is amazing, great acting and story!"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    out = trainer.model(**inputs)
    label = "正面" if out.logits.argmax().item() == 1 else "负面"
    print(f"'{text}' → {label}")


if __name__ == "__main__":
    main()
