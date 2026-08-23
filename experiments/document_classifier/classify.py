# Phase 3: Document Classifier (Hugging Face BERT fine-tuning)
# Fine-tunes DistilBERT on a small labeled dataset to classify short text
# snippets into 4 topics: AI, Finance, Healthcare, Security.

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"
LABELS = ["AI", "Finance", "Healthcare", "Security"]

# 10 short example texts per topic (40 total) - small on purpose, this is a
# learning demo, not a production dataset.
TEXTS = [
    # AI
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
    # Finance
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
    # Healthcare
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
    # Security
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

# labels line up with the 4 blocks of 10 texts above: 0=AI, 1=Finance, 2=Healthcare, 3=Security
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


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": (preds == labels).mean()}


def main():
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        TEXTS, LABEL_IDS, test_size=0.2, stratify=LABEL_IDS, random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_enc = tokenizer(train_texts, truncation=True, padding=True, return_tensors="pt")
    test_enc = tokenizer(test_texts, truncation=True, padding=True, return_tensors="pt")

    train_dataset = TextDataset(train_enc, train_labels)
    test_dataset = TextDataset(test_enc, test_labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS)
    )

    args = TrainingArguments(
        output_dir="./experiments/document_classifier/output",
        num_train_epochs=8,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        logging_steps=5,
        report_to=[],
        save_strategy="no",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    results = trainer.evaluate()
    print(f"\nTest accuracy: {results['eval_accuracy']:.2f}")

    # sanity check on a brand-new sentence the model never saw
    sample = "The startup raised a new round of funding from venture capitalists."
    inputs = tokenizer(sample, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    pred_label = LABELS[logits.argmax().item()]
    print(f"Sample: '{sample}'\nPredicted category: {pred_label}")


if __name__ == "__main__":
    main()
