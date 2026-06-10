# Flipkart Gridlock Hackathon 2.0 — Traffic Demand Prediction

A machine learning pipeline to predict normalized urban traffic demand (`demand`) across geohash locations and timestamps for Day 49, trained on historical data from Days 48 and 49.

---

## Problem Statement

Given road-level features (geohash, time of day, weather, road type, etc.) for thousands of city locations, the task is to predict the **normalized traffic demand** — a float in `[0.0, 1.0]` — for each location at each time slot on the target test day.

**Evaluation Metric:**
```
score = max(0, 100 × R² Score)
```

---

## Project Structure

```
flipkart/
├── dataset/
│   ├── train.csv               # Training data (Days 48 & 49 morning)
│   ├── test.csv                # Test data (Day 49 remaining hours)
│   └── sample_submission.csv   # Expected output format
├── outputs/
│   └── submission.csv          # Final prediction file
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocess.py           # Data loading, cleaning, and imputation
│   ├── features.py             # Time and spatial feature extraction
│   ├── train.py                # Model training and cross-validation
│   └── utils.py                # Logging and submission validation
├── main.py                     # Pipeline entry point
└── README.md
```

---

## Dataset

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `train.csv` | 77,299 | 11 | Days 48 (full) + Day 49 (0:00–2:00 AM) |
| `test.csv` | 41,778 | 10 | Day 49 (2:15 AM – 1:45 PM) |
| `sample_submission.csv` | 5 | 2 | Format reference |

### Feature Columns

| Column | Type | Description |
|--------|------|-------------|
| `Index` | int | Row identifier |
| `geohash` | string | 6-character geohash of the location |
| `day` | int | Day number (48 = reference day, 49 = target day) |
| `timestamp` | string | Time slot in `H:MM` format (15-min intervals) |
| `RoadType` | string | Residential / Street / Highway |
| `NumberofLanes` | int | Number of lanes on the road |
| `LargeVehicles` | string | Allowed / Not Allowed |
| `Landmarks` | string | Yes / No |
| `Temperature` | float | Ambient temperature |
| `Weather` | string | Sunny / Rainy / Foggy / Snowy |
| `demand` | float | **Target:** normalized traffic demand in `[0.0, 1.0]` |

---

## Approach

### 1. Preprocessing
- Binary flags (`LargeVehicles`, `Landmarks`) mapped to integer `0/1`.
- Missing categorical values (`RoadType`, `Weather`) filled with `"Unknown"`.
- Missing `Temperature` imputed with the training set median (leak-free).

### 2. Feature Engineering
- **Temporal features:** absolute minutes from midnight, cyclical sine/cosine transforms, rush hour and late night flags.
- **Spatial features:** 4-char and 5-char geohash prefix regions (`region4`, `region5`).
- **Day 48 baseline profiles:** overall and hourly mean, median, and standard deviation per geohash and per region — computed strictly from Day 48 to avoid leakage into Day 49.
- **Same-day morning anchoring:** mean demand during Day 49's known early morning window (0:00 to the latest available training hour) per geohash and region — computed out-of-fold to prevent target leakage.

### 3. Model Training
- **Algorithm:** LightGBM Regressor (`gbdt`)
- **Validation:** 5-Fold Cross-Validation
- **Ensemble:** Predictions averaged across 3 random seeds (42, 100, 2026) for stability
- **Early stopping:** 50 rounds on validation RMSE

### 4. Submission Validation
- Row count verified dynamically from `test.csv`.
- Column names verified against `sample_submission.csv`.
- No NaN values allowed in predictions.
- All predictions clipped to `[0.0, 1.0]`.

---

## Results

| Metric | Score |
|--------|-------|
| Overall OOF R² | **0.96251** (96.25%) |
| Day 48 OOF R² | **0.96299** (96.30%) |
| Day 49 OOF R² | **0.95818** (95.82%) |

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn lightgbm
```

### 2. Place Dataset Files

Make sure the following files are in the `dataset/` folder:
```
dataset/train.csv
dataset/test.csv
dataset/sample_submission.csv
```

### 3. Run the Pipeline

```bash
python main.py
```

The final submission file will be saved to:
```
outputs/submission.csv
```

---

## Submission Format

The output file must contain exactly **41,778 rows** and **2 columns**:

```csv
Index,demand
0,0.082341
1,0.054219
...
```

- `Index` — integer row identifier matching the test set.
- `demand` — predicted normalized traffic demand, float in `[0.0, 1.0]`.
