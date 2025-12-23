# Bot/Propaganda Detection Pipeline

A production-ready anomaly detection + BERT fine-tuning pipeline for identifying bot and propaganda accounts on Reddit.

## Overview

This project combines **statistical anomaly detection** (Isolation Forest + Local Outlier Factor) with **deep learning** (BERT) to detect bot and propaganda-spreading accounts in Reddit discussions.

### Key Features

- **Hybrid Detection**: Global (Isolation Forest) + Local (LOF) anomaly detection for robust bot identification
- **BERT Fine-tuning**: Text-based classification trained on detected bot comments
- **Caching System**: Anomaly labels cached to skip expensive re-computation
- **GPU Support**: Full CUDA acceleration for training
- **Production Ready**: Comprehensive error handling and debugging output

## Dataset

- **Source**: Reddit discussions on Russia-Ukraine conflict + Palestine-Israel conflict
- **Size**: ~5.9M comments from ~558K users
- **Features**: 25+ behavioral, temporal, engagement, and karma-based features

## Installation

```bash
git clone https://github.com/yourusername/bot-propaganda-detection.git
cd bot-propaganda-detection
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- CUDA 11.8+ (optional, for GPU acceleration)
- 16GB+ RAM recommended

## Usage

### Running the Full Pipeline

```bash
python bot_detection_pipeline.py
```

**Stages:**
1. **[1-5/6] Anomaly Detection** (cached after first run)
   - Load data and compute behavioral features
   - Isolation Forest + Local Outlier Factor detection
   - Consensus labeling
   
2. **[6/6] BERT Training**
   - Tokenize comments
   - Fine-tune `distilbert-base-uncased` on 50K comments
   - Evaluate on held-out validation set

**Outputs:**
- `anomaly_labels_cache.pkl` – Cached user labels (skip re-computation)
- `bot_predictions.csv` – Final user-level predictions
- `./final_bot_detector_model/` – Trained BERT model + tokenizer

### Expected Results

```
Isolation Forest: ~16.7K anomalies
Local Outlier Factor: ~16.7K anomalies
Consensus high-confidence: ~3.9K
Final bot_label: ~16.7K

BERT F1-Score: ~0.70-0.80 (depending on the sample size)
```

## Project Structure

```
bot-propaganda-detection/
├── bot_detection_pipeline.py     # Main script (all-in-one)
├── analysis_and_results.ipynb    # Unstructured analysis notebook
│                                  # (used for presentation plots)
├── requirements.txt
├── .gitignore
├── README.md
└── outputs/                       # Created at runtime
    ├── bot_predictions.csv
    ├── anomaly_labels_cache.pkl
    └── final_bot_detector_model/
```

## How It Works

### 1. Anomaly Detection (Global vs Local)

**Isolation Forest** (Global)
- Compares each user to the entire population
- Flags behavior that's unusual across all dimensions
- Good for catching extreme outliers

**Local Outlier Factor** (Local)
- Compares each user to their k-nearest neighbors (k=40)
- Flags users whose density is much lower than peers
- Good for catching context-specific anomalies

**Consensus**
- Both algorithms must agree for high-confidence bot label
- Reduces false positives

### 2. Feature Engineering

**Behavioral**: comment count, length variance, link percentage
**Engagement**: upvotes, downvotes, controversy ratio
**Temporal**: account age, activity span, posting regularity
**Karma**: total karma, comment karma, karma ratio

### 3. BERT Training

- Model: `distilbert-base-uncased` (lightweight, fast)
- Data: 50K sampled comments (balanced train/val)
- Epochs: 2 | Batch size: 16 | Learning rate: 2e-5
- Metrics: Accuracy, F1, Precision, Recall

## Configuration

Edit these in `bot_detection_pipeline.py`:

```python
CONTAMINATION = 0.03           # Expected anomaly rate (3%)
VERIFICATION_BOOST = 0.5       # Boost score for verified accounts
SAMPLE_SIZE = 50_000           # Comments sampled for BERT
MODEL_NAME = "distilbert-base-uncased"  # BERT model variant
```

## Notes

- **First run is slow** (~5-10 min for anomaly detection). Subsequent runs load cached labels (~30 sec).
- **GPU not required** but strongly recommended for BERT training (~15-30 min on CPU, ~2-3 min on GPU).
- **Token limit**: BERT input is truncated to 256 tokens (adjustable in `tokenize_batch()`).
- **Limitations:** The model was trained using 50K samples due to hardware limitations. Training on 500K is advised.
- The analysis notebook (`analysis_and_results.ipynb`) is unstructured but contains plots and detailed exploration used in the presentation.

## License

MIT License – see LICENSE file for details.