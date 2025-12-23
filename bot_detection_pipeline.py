# ============================================================================
# BOT/PROPAGANDA DETECTION: OPTIMIZED PIPELINE WITH CACHING & DEBUGGING
# ============================================================================
"""
Main bot detection pipeline combining Isolation Forest + LOF anomaly detection
with BERT fine-tuning for text classification.

Usage:
    python bot_detection_pipeline.py

Output:
    - anomaly_labels_cache.pkl: Cached user labels (reused on subsequent runs)
    - bot_predictions.csv: User-level predictions
    - final_bot_detector_model/: Trained BERT model + tokenizer
"""

import os
import pickle
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

print("=" * 80)
print("BOT DETECTION PIPELINE (with caching & debugging)")
print("=" * 80)

# GPU SETUP
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice: {device}")
if torch.cuda.is_available():
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

# ============================================================================
# [1-5/6] LOAD OR COMPUTE LABELS (with caching)
# ============================================================================

LABELS_CACHE = "anomaly_labels_cache.pkl"

if Path(LABELS_CACHE).exists():
    print(f"\n[CACHE] Loading pre-computed labels from {LABELS_CACHE}...")
    with open(LABELS_CACHE, "rb") as f:
        cache_data = pickle.load(f)

    user_full = cache_data["user_full"]
    df = cache_data["df"]
    print(f"  ✓ Loaded {len(user_full):,} users and {len(df):,} comments")
    print("  ✓ Bot labels already computed (skip sections [1-5])")

else:
    print("\n[1/6] LOADING DATA...")
    df = pd.read_csv(
        "/kaggle/input/public-opinion-russia-ukraine-war-updated-daily/reddit_opinion_ru_ua.csv",
        parse_dates=["created_time", "user_account_created_time", "post_created_time"],
    )
    print(f"  ✓ Loaded {len(df):,} comments from {df['author_name'].nunique():,} users")

    # Comment-level features
    df["comment_length"] = df["self_text"].fillna("").str.len()
    df["has_link"] = (
        df["self_text"]
        .fillna("")
        .str.contains(r"http|www", regex=True, na=False)
        .astype(int)
    )

    df = df.sort_values(["author_name", "created_time"], ignore_index=True)
    df["prev_time"] = df.groupby("author_name", sort=False)["created_time"].shift(1)
    df["time_delta"] = (df["created_time"] - df["prev_time"]).dt.total_seconds()
    print("  ✓ Comment-level features: length, links, time_delta")

    # USER-LEVEL AGGREGATION
    print("\n[2/6] AGGREGATING TO USER LEVEL...")
    agg_dict = {
        "n_comments": ("comment_id", "count"),
        "n_unique_posts": ("post_id", "nunique"),
        "avg_comment_length": ("comment_length", "mean"),
        "median_comment_length": ("comment_length", "median"),
        "std_comment_length": ("comment_length", "std"),
        "pct_links": ("has_link", "mean"),
        "avg_score": ("score", "mean"),
        "median_score": ("score", "median"),
        "avg_ups": ("ups", "mean"),
        "avg_downs": ("downs", "mean"),
        "pct_controversial": ("controversiality", "mean"),
        "first_comment": ("created_time", "min"),
        "last_comment": ("created_time", "max"),
        "avg_time_delta": ("time_delta", "mean"),
        "median_time_delta": ("time_delta", "median"),
        "std_time_delta": ("time_delta", "std"),
        "min_time_delta": ("time_delta", "min"),
        "max_time_delta": ("time_delta", "max"),
    }

    user = df.groupby("author_name", sort=False).agg(**agg_dict).reset_index()

    user_info = (
        df.groupby("author_name", sort=False)
        .agg(
            {
                "user_account_created_time": "first",
                "user_total_karma": "first",
                "user_comment_karma": "first",
                "user_link_karma": "first",
                "user_awardee_karma": "first",
                "user_awarder_karma": "first",
                "user_is_verified": "first",
            }
        )
        .reset_index()
    )

    user_full = user.merge(user_info, on="author_name", how="left")
    print(f"  ✓ Aggregated to {len(user_full):,} users")

    # DERIVED FEATURES
    print("\n[3/6] DERIVED FEATURES...")

    def compute_derived_features(df_user):
        df_user["account_age_days"] = (
            (df_user["last_comment"] - df_user["user_account_created_time"])
            .dt.days.fillna(0)
            .clip(lower=1)
        )
        df_user["activity_span_days"] = (
            (df_user["last_comment"] - df_user["first_comment"])
            .dt.days.fillna(0)
            .clip(lower=1)
        )
        df_user["posts_per_day"] = df_user["n_comments"] / (
            df_user["activity_span_days"] + 0.1
        )
        df_user["ups_downs_ratio"] = (
            (df_user["avg_ups"] + 1) / (df_user["avg_downs"] + 1)
        ).clip(upper=1000)
        df_user["karma_ratio"] = (
            (df_user["user_comment_karma"] + 1)
            / (df_user["user_total_karma"].abs() + 1)
        ).clip(0, 1)
        df_user["time_regularity"] = (
            df_user["std_time_delta"] / (df_user["avg_time_delta"].fillna(1) + 1)
        ).fillna(0)
        df_user["content_consistency"] = (
            df_user["std_comment_length"] / (df_user["avg_comment_length"] + 1)
        ).fillna(0)
        return df_user

    user_full = compute_derived_features(user_full)
    print("  ✓ Derived features computed")

    # FEATURE MATRIX
    print("\n[4/6] FEATURE MATRIX...")

    BEHAVIOR_FEATURES = [
        "n_comments",
        "n_unique_posts",
        "avg_comment_length",
        "median_comment_length",
        "std_comment_length",
        "pct_links",
        "pct_controversial",
    ]
    ENGAGEMENT_FEATURES = [
        "avg_score",
        "median_score",
        "avg_ups",
        "avg_downs",
        "ups_downs_ratio",
    ]
    TEMPORAL_FEATURES = [
        "account_age_days",
        "activity_span_days",
        "posts_per_day",
        "avg_time_delta",
        "median_time_delta",
        "std_time_delta",
        "min_time_delta",
        "max_time_delta",
        "time_regularity",
    ]
    KARMA_FEATURES = [
        "user_total_karma",
        "user_comment_karma",
        "user_link_karma",
        "user_awardee_karma",
        "user_awarder_karma",
        "karma_ratio",
    ]

    ALL_FEATURES = (
        BEHAVIOR_FEATURES + ENGAGEMENT_FEATURES + TEMPORAL_FEATURES + KARMA_FEATURES
    )

    X = user_full[ALL_FEATURES].copy()

    count_cols = ["n_comments", "n_unique_posts"]
    X[count_cols] = X[count_cols].fillna(0)

    for col in TEMPORAL_FEATURES:
        if col in X.columns and X[col].isna().sum() > 0:
            X[col].fillna(X[col].median(), inplace=True)

    for col in KARMA_FEATURES + ENGAGEMENT_FEATURES:
        if col in X.columns:
            X[col].fillna(0, inplace=True)

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("  ✓ Features standardized")

    # ANOMALY DETECTION
    print("\n[5/6] ANOMALY DETECTION (this may take some minutes)...")

    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor

    CONTAMINATION = 0.03
    VERIFICATION_BOOST = 0.5

    iso_forest = IsolationForest(
        n_estimators=300,
        contamination=CONTAMINATION,
        random_state=42,
        n_jobs=-1,
    )
    iso_predictions = iso_forest.fit_predict(X_scaled)
    iso_scores = iso_forest.score_samples(X_scaled)
    user_full["iso_label"] = iso_predictions
    user_full["iso_score"] = iso_scores
    user_full["iso_anomaly"] = (iso_predictions == -1).astype(int)
    print(f"  ✓ Isolation Forest: {(iso_predictions == -1).sum():,} anomalies")

    n_neighbors = min(40, max(5, len(user_full) // 100))
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=CONTAMINATION,
        novelty=False,
        n_jobs=-1,
    )
    lof_predictions = lof.fit_predict(X_scaled)
    lof_scores = -lof.negative_outlier_factor_
    user_full["lof_label"] = lof_predictions
    user_full["lof_score"] = lof_scores
    user_full["lof_anomaly"] = (lof_predictions == -1).astype(int)
    print(f"  ✓ Local Outlier Factor: {(lof_predictions == -1).sum():,} anomalies")

    user_full["consensus_anomaly"] = (
        (user_full["iso_anomaly"] == 1) & (user_full["lof_anomaly"] == 1)
    ).astype(int)
    print(f"  ✓ Consensus: {user_full['consensus_anomaly'].sum():,} high-confidence")

    user_full["anomaly_score"] = user_full["iso_score"] + VERIFICATION_BOOST * user_full[
        "user_is_verified"
    ].astype(int)
    threshold = user_full["anomaly_score"].quantile(CONTAMINATION)
    user_full["bot_label"] = (user_full["anomaly_score"] < threshold).astype(int)
    print(f"  ✓ Final bot_label: {user_full['bot_label'].sum():,}")

    # CACHE LABELS
    print(f"\n[CACHE] Saving labels to {LABELS_CACHE}...")
    with open(LABELS_CACHE, "wb") as f:
        pickle.dump({"user_full": user_full, "df": df}, f)
    print("  ✓ Cache saved. Next runs will skip anomaly detection.")

# ============================================================================
# [6/6] BERT TRAINING
# ============================================================================

print("\n[6/6] PREPARING DATA FOR BERT...")

if "bot_label" not in user_full.columns:
    raise RuntimeError("bot_label not in user_full. Run anomaly detection first.")

# Merge labels onto comments
df = df.merge(
    user_full[["author_name", "bot_label"]],
    on="author_name",
    how="left",
)
df["label"] = df["bot_label"].fillna(0).astype(int)

df_train = df[(df["self_text"].notna()) & (df["self_text"].str.len() > 0)].copy()
texts = df_train["self_text"].values
labels = df_train["label"].values

n_class_0 = (labels == 0).sum()
n_class_1 = (labels == 1).sum()

print(f"  ✓ Training set: {len(texts):,} comments")
print(f"  ✓ Class 0 (human): {n_class_0:,}")
print(f"  ✓ Class 1 (bot):   {n_class_1:,}")

if n_class_0 == 0 or n_class_1 == 0:
    print("\n  ✗ ERROR: one class is empty, cannot train.")
    raise SystemExit

from sklearn.model_selection import train_test_split

print("\n  Splitting data...")
try:
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print("  ✓ Stratified split successful")
except Exception as e:
    print(f"  ⚠ Stratified split failed: {e}")
    print("  Falling back to non-stratified split...")
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

print(
    f"  ✓ Train: {len(train_texts):,} "
    f"(class 0: {(train_labels == 0).sum():,}, class 1: {(train_labels == 1).sum():,})"
)
print(
    f"  ✓ Val:   {len(val_texts):,} "
    f"(class 0: {(val_labels == 0).sum():,}, class 1: {(val_labels == 1).sum():,})"
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\n  Tokenizing texts...")


def tokenize_batch(text_list, batch_size=500):
    enc = {"input_ids": [], "attention_mask": [], "token_type_ids": []}
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i : i + batch_size]
        out = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=256,
            return_tensors=None,
        )
        for k in enc.keys():
            # token_type_ids may be missing (e.g. for some models)
            if k in out:
                enc[k].extend(out[k])
            else:
                if len(enc[k]) == 0:
                    enc[k] = [[0] * len(out["input_ids"][0])] * len(out["input_ids"])
                else:
                    enc[k].extend([[0] * len(out["input_ids"][0])] * len(out["input_ids"]))
    return enc


SAMPLE_SIZE = 50_000

if len(train_texts) > SAMPLE_SIZE:
    sample_idx = np.random.choice(len(train_texts), SAMPLE_SIZE, replace=False)
    train_texts = train_texts[sample_idx]
    train_labels = train_labels[sample_idx]

# Tokenize only the sample
train_encodings = tokenize_batch(list(train_texts), batch_size=500)
val_encodings = tokenize_batch(list(val_texts), batch_size=500)

print("  ✓ Tokenization complete")


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels_arr):
        self.encodings = encodings
        self.labels = labels_arr

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


train_ds = TextDataset(train_encodings, train_labels)
val_ds = TextDataset(val_encodings, val_labels)

print("  ✓ Datasets created")

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model = model.to(device)
print(f"  ✓ Model loaded and moved to {device}")


def compute_metrics(pred):
    labs = pred.label_ids
    preds = np.argmax(pred.predictions, axis=-1)
    return {
        "accuracy": accuracy_score(labs, preds),
        "f1": f1_score(labs, preds, average="weighted", zero_division=0),
        "precision": precision_score(labs, preds, average="weighted", zero_division=0),
        "recall": recall_score(labs, preds, average="weighted", zero_division=0),
    }


if torch.cuda.is_available():
    print("\n[DEBUG] GPU memory before training:")
    print(f"  Allocated: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")
    print(f"  Reserved:  {torch.cuda.memory_reserved(device) / 1e9:.2f} GB")

training_args = TrainingArguments(
    output_dir="./bot_detector_model",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    fp16=True,
    dataloader_pin_memory=False,
    dataloader_num_workers=0,
    report_to="none",
    seed=42,
)

print("\n[DEBUG] Training config:")
print(f"  Train batch size: {training_args.per_device_train_batch_size}")
print(f"  Eval batch size:  {training_args.per_device_eval_batch_size}")
print(f"  Num epochs:       {training_args.num_train_epochs}")
print(f"  Logging steps:    {training_args.logging_steps}")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
)

total_steps = (
    len(train_ds) // training_args.per_device_train_batch_size
    * training_args.num_train_epochs
)
print("\n[TRAINING] Starting BERT fine-tuning...")
print(f"  Approx. total steps: {total_steps}")

try:
    trainer.train()
    print("\n  ✓ Training complete!")
except Exception as e:
    print(f"\n  ✗ Training failed: {e}")
    traceback.print_exc()
    raise SystemExit

final_results = trainer.evaluate()
print(f"  Accuracy: {final_results['eval_accuracy']:.4f}")
print(f"  F1:       {final_results['eval_f1']:.4f}")

print("\n" + "=" * 80)
print("PIPELINE COMPLETE!")
print("=" * 80)

results_df = user_full[["author_name", "n_comments", "bot_label", "anomaly_score"]].copy()
results_df.to_csv("bot_predictions.csv", index=False)
print("✓ Predictions: bot_predictions.csv")

model.save_pretrained("./final_bot_detector_model")
tokenizer.save_pretrained("./final_bot_detector_model")
print("✓ Model: final_bot_detector_model/")

print("\nFinal stats:")
print(f"  Total users:      {len(user_full):,}")
print(f"  Flagged as bots:  {user_full['bot_label'].sum():,}")
print(f"  BERT F1-Score:    {final_results['eval_f1']:.4f}")
print("\n" + "=" * 80 + "\n")
