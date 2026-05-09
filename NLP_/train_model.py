import pandas as pd
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support


DATA_PATH = "/Users/tanmayjaipuriar/Downloads/Dark_Pattern/NLP_Dataset/dp_final_dataset_april_3k.csv"
TEXT_COL = "Title"
LABEL_COL = "Category"

df = pd.read_csv(DATA_PATH)[[TEXT_COL, LABEL_COL]].dropna()

print("\n Original Labels:")
print(df[LABEL_COL].value_counts())

#Mapping to mathur way of categorization
mapping = {
    "Urgency": "Scarcity",
    "Scarcity": "Scarcity",
    "Social Proof": "Social Proof",
    "Misdirection": "Interface Interference",
    "Obstruction": "Obstruction",
    "Sneaking": "Sneaking",
    "Forced Action": "Forced Action",
    "Not Dark Pattern": "None"
}

df["mathur_label"] = df[LABEL_COL].map(mapping)

print("\nAfter Mapping (Mathur Labels):")
print(df["mathur_label"].value_counts())

# Drop unmapped rows
df = df.dropna(subset=["mathur_label"])
#Encoding labels
labels = sorted(df["mathur_label"].unique())
label2id = {l:i for i,l in enumerate(labels)}
id2label = {i:l for l,i in label2id.items()}

df["label"] = df["mathur_label"].map(label2id)

print("\nLabel Encoding:")
print(label2id)

# Splitting
train_df, val_df = train_test_split(
    df, test_size=0.1, stratify=df["label"], random_state=42
)

train_ds = Dataset.from_pandas(train_df)
val_ds = Dataset.from_pandas(val_df)

#Tokenization
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch[TEXT_COL], truncation=True, padding="max_length", max_length=128)

train_ds = train_ds.map(tokenize, batched=True)
val_ds = val_ds.map(tokenize, batched=True)

train_ds.set_format(type="torch", columns=["input_ids","attention_mask","label"])
val_ds.set_format(type="torch", columns=["input_ids","attention_mask","label"])

# Model
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
)

#Metrices
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    p,r,f,_ = precision_recall_fscore_support(labels, preds, average="weighted")
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "f1": f, "precision": p, "recall": r}

# Training 
training_args = TrainingArguments(
    output_dir="./model_out",
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    fp16=torch.cuda.is_available(),
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics
)

trainer.train()

#Final Evaluation
preds = trainer.predict(val_ds)
y_true = preds.label_ids
y_pred = np.argmax(preds.predictions, axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=labels))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

#Save
trainer.save_model("./model_out")
tokenizer.save_pretrained("./model_out")

print("\nModel saved in ./model_out")