import pandas as pd
import torch
import re
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

########################################
# Step 1: Load Dataset
########################################

df = pd.read_csv(r"C:\Users\haris\End_to_end_project\BERT_sentiment\feedback_data.csv")

print("Dataset Sample:")
print(df.head())

print("\nSentiment Distribution:")
print(df['sentiment'].value_counts())


########################################
# Step 2: Light Cleaning (IMPORTANT ⚠️)
# Do NOT overclean for BERT models
########################################

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    return text

df['clean_text'] = df['feedback_text'].apply(clean_text)
df = df.dropna().reset_index(drop=True)


########################################
# Step 3: Encode Labels
########################################

label_dict = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
df['label'] = df['sentiment'].map(label_dict)

########################################
# Step 4: Train / Validation Split
########################################

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['clean_text'],
    df['label'],
    test_size=0.2,
    stratify=df['label'],   # VERY IMPORTANT for balanced training
    random_state=42
)

print(f"\nTraining samples: {len(train_texts)}")
print(f"Validation samples: {len(val_texts)}")


########################################
# Step 5: Convert to HuggingFace Dataset
########################################

train_dataset = Dataset.from_dict({
    "text": train_texts.tolist(),
    "label": train_labels.tolist()
})

val_dataset = Dataset.from_dict({
    "text": val_texts.tolist(),
    "label": val_labels.tolist()
})


########################################
# Step 6: Load Tokenizer
########################################

MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_function(example):
    return tokenizer(
        example["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)

train_dataset.set_format(
    type='torch',
    columns=['input_ids', 'attention_mask', 'label']
)

val_dataset.set_format(
    type='torch',
    columns=['input_ids', 'attention_mask', 'label']
)


########################################
# Step 7: Load Model
########################################

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)


########################################
# Step 8: Metrics
########################################

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average='weighted'
    )

    acc = accuracy_score(labels, preds)

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }


########################################
# Step 9: Training Arguments
########################################

training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=50,
    eval_strategy='epoch',
    save_strategy='epoch',
    learning_rate=2e-5,
    logging_steps=10,
    load_best_model_at_end=True,              # ✅ required for EarlyStoppingCallback
    metric_for_best_model='f1',               # ✅ choose the metric you want to monitor
    greater_is_better=True                     # ✅ f1: higher is better
)




########################################
# Step 10: Trainer
########################################

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)



########################################
# Step 11: Train 🚀
########################################

trainer.train()


########################################
# Step 12: Evaluate
########################################

results = trainer.evaluate()

print("\n🔥 Evaluation Results:")
print(results)


########################################
# Step 13: Test Prediction
########################################

test_feedback = "System missed a theft today, poor detection"

inputs = tokenizer(
    test_feedback,
    return_tensors='pt',
    truncation=True,
    padding=True
)

with torch.no_grad():
    outputs = model(**inputs)

pred = torch.argmax(outputs.logits, dim=1).item()

label_map = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

print("\nTest Feedback:", test_feedback)
print("Predicted Sentiment:", label_map[pred])


########################################
# Step 14: Save Model ✅
########################################

model.save_pretrained("retail_sentiment_distilbert")
tokenizer.save_pretrained("retail_sentiment_distilbert")

print("\n✅ Model saved successfully!")
