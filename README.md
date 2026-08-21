# Movie Recommendation System
# By: Kevin Garcia

## Description
A movie recommendation system built using two machine learning models:
- **SVD (Singular Value Decomposition)** — Main model
- **Collaborative Filtering** — Baseline model

The system uses the MovieLens 100K dataset to generate personalized movie recommendations based on historical user rating data.

## Files
- `recommender_system.py` — Main Python code
- `u1.base` / `u1.test` — Primary training/testing split (80/20), used for the main SVD and CF evaluation
- `u2.base`–`u5.test` — Remaining 4 pre-defined train/test splits, used for 5-fold cross-validation
- `u.item` — Movie titles and genres

## Requirements
- Python 3 & above
- NumPy

## Installation
Install NumPy by running in terminal: pip install numpy

## How to Run
1. Make sure all files are in the same folder
2. Open terminal in that folder
3. Run: python recommender_system.py
4. Prompt will show up asking to enter a User ID between 1 and 943

## Output
The program will print:
- Number of training and testing ratings loaded
- User-movie matrix shape
- SVD evaluation results on the u1 split (RMSE, MAE)
- 5-fold cross-validation results: per-fold RMSE/MAE (u1–u5) and their averages
- CF and SVD evaluation results (RMSE, MAE, Precision@10)
- Prompt: "Enter a user ID (1-943) to get recommendations for selected user: "
- Selected user's average rating
- Top 5 movies the user has already rated
- Top 10 personalized movie recommendations with predicted ratings

## Results
| Metric | CF (Baseline) | SVD (Main Model) |
|---|---|---|
| RMSE | 1.3083 | 1.0281 |
| MAE | 0.9868 | 0.8158 |
| Precision@10 | 0.0038 | 0.2178 |

## 5-Fold Cross-Validation (SVD)
SVD was retrained and re-evaluated on all 5 predefined MovieLens 100K splits (u1–u5) to confirm results generalize beyond a single train/test split.

| Fold | RMSE | MAE |
|---|---|---|
| 1 (u1) | 1.0281 | 0.8158 |
| 2 (u2) | 1.0104 | 0.8016 |
| 3 (u3) | 0.9939 | 0.7884 |
| 4 (u4) | 0.9998 | 0.7946 |
| 5 (u5) | 1.0047 | 0.8015 |
| **Average** | **1.0074** | **0.8004** |

The low variance across folds confirms the model's performance is stable and not dependent on a single lucky train/test split.