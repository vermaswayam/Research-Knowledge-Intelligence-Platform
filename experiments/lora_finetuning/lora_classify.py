# Phase 10: LoRA fine-tuning with PEFT — compare base vs adapted model.
# Same 4-class text task as Phase 3, but only low-rank adapter weights train.

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"
LABELS = ["AI", "Finance", "Healthcare", "Security"]

# Same tiny dataset as experiments/document_classifier/classify.py
TEXTS = [
    "The neural network was trained using backpropagation and gradient descent.",
    "Transformers use self-attention to process sequences in parallel.",
    "The chatbot generates responses using a large language model.",
    "Computer vision models can now classify images with high accuracy.",
    "Reinforcement learning agents learn by trial and error with rewards.",
    "The model was fine-tuned on a labeled dataset for text classification.",
    "GPT-style models predict the next token given the previous context.",
    "Embeddings represent words as dense numerical vectors.",
    "Researchers published a new benchmark for evaluating language models.",
    "Convolutional neural networks are widely used for image recognition.",
    "The stock market rallied after the central bank cut interest rates.",
    "Investors are worried about rising inflation and bond yields.",
    "The company reported strong quarterly earnings and revenue growth.",
    "Mutual funds diversify risk by investing across many asset classes.",
    "The Federal Reserve raised interest rates to control inflation.",
    "Cryptocurrency prices dropped sharply after the market crash.",
    "The bank approved a new loan for the small business expansion.",
    "Analysts predict a recession if consumer spending keeps falling.",
    "The IPO raised millions of dollars on its first trading day.",
    "Portfolio diversification helps reduce long-term investment risk.",
    "The hospital admitted several patients with severe flu symptoms.",
    "Doctors recommend regular exercise to prevent heart disease.",
    "The vaccine trial showed a strong immune response in participants.",
    "Patients with diabetes need to monitor their blood sugar levels.",
    "The surgeon performed a successful heart transplant operation.",
    "New cancer treatments are showing promising results in clinical trials.",
    "The clinic offers free checkups for elderly patients every month.",
    "Nurses play a critical role in patient care and recovery.",
    "The pharmacy dispensed antibiotics for the bacterial infection.",
    "Mental health awareness has improved access to therapy services.",
    "Hackers exploited a vulnerability to breach the company's servers.",
    "The firewall blocked several suspicious login attempts overnight.",
    "Encryption protects sensitive data from unauthorized access.",
    "The malware spread through phishing emails sent to employees.",
    "Security researchers discovered a zero-day exploit in the software.",
    "Two-factor authentication adds an extra layer of account security.",
    "The data breach exposed millions of customer records online.",
    "Penetration testers simulate attacks to find system weaknesses.",
    "Ransomware encrypted the hospital's files and demanded payment.",
    "The company patched the vulnerability after the security audit.",
]
LABEL_IDS = [i // 10 for i in range(len(TEXTS))]


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def accuracy_on_texts(model, tokenizer, texts, labels):
    model.eval()
    correct = 0
    with torch.no_grad():
        for text, label in zip(texts, labels):
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            logits = model(**inputs).logits
            if logits.argmax().item() == label:
                correct += 1
    return correct / len(labels)


def trainable_param_counts(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main():
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        TEXTS, LABEL_IDS, test_size=0.2, stratify=LABEL_IDS, random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_enc = tokenizer(train_texts, truncation=True, padding=True, return_tensors="pt")
    test_enc = tokenizer(test_texts, truncation=True, padding=True, return_tensors="pt")
    train_dataset = TextDataset(train_enc, train_labels)
    test_dataset = TextDataset(test_enc, test_labels)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS)
    )
    base_acc = accuracy_on_texts(base_model, tokenizer, test_texts, test_labels)
    _, base_total = trainable_param_counts(base_model)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_lin", "k_lin", "v_lin", "out_lin"],
        modules_to_save=["classifier", "pre_classifier"],
    )
    lora_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS)
    )
    lora_model = get_peft_model(lora_model, lora_config)
    lora_trainable, lora_total = trainable_param_counts(lora_model)

    print("\nParameter comparison")
    print(f"  Base model trainable: {base_total:,} / {base_total:,} (100%)")
    print(
        f"  LoRA model trainable: {lora_trainable:,} / {lora_total:,} "
        f"({100 * lora_trainable / lora_total:.2f}%)"
    )

    args = TrainingArguments(
        output_dir="./experiments/lora_finetuning/output",
        num_train_epochs=12,
        learning_rate=2e-4,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        logging_steps=5,
        report_to=[],
        save_strategy="no",
    )

    trainer = Trainer(
        model=lora_model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=lambda p: {
            "accuracy": (np.argmax(p.predictions, axis=-1) == p.label_ids).mean()
        },
    )

    trainer.train()
    lora_acc = accuracy_on_texts(lora_model, tokenizer, test_texts, test_labels)

    print("\nTest accuracy comparison (same held-out split as Phase 3)")
    print(f"  Base (pretrained head, no task training): {base_acc:.0%}")
    print(f"  LoRA fine-tuned:                         {lora_acc:.0%}")
    print("  Full fine-tune (Phase 3):                run classify.py for ~100%")

    sample = "The startup raised a new round of funding from venture capitalists."
    inputs = tokenizer(sample, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        pred = LABELS[lora_model(**inputs).logits.argmax().item()]
    print(f"\nSample: '{sample}'")
    print(f"LoRA prediction: {pred}")


if __name__ == "__main__":
    main()
