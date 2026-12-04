# Grammar Scoring Engine for Spoken Audio

SHL Hiring Assessment 2026 (SHL Labs). The model predicts a continuous grammar score from 0 to 5 for a 45-60 second spoken audio clip.

## Results

Training set: 769 clips. Baseline RMSE when predicting the mean score: 1.238.

| Model    | Train RMSE | CV RMSE | CV Pearson |
|----------|-----------:|--------:|-----------:|
| Ridge    | 0.2789     | 0.6344  | 0.8588     |
| SVR      | 0.4500     | 0.9664  | 0.6291     |
| HGB      | 0.2595     | 0.7322  | 0.8074     |
| **Ensemble** | **0.2654** | **0.6296** | **0.8616** |

- **Training RMSE (final ensemble): 0.2654.**
- CV figures come from 5-fold out-of-fold predictions and are the realistic estimate for unseen data. Train RMSE is lower because the models are scored on data they were fitted to.
- Ensemble weights (non-negative least squares on out-of-fold predictions): Ridge 0.825, SVR 0.0, HGB 0.175. They are fitted on the same predictions that are scored, so the CV figure is very slightly optimistic.

## Approach

```
audio -> Whisper-small transcript -> hand-crafted linguistic features
                                  -> GPT-2 negative log-likelihood features
                                  -> MPNet sentence embedding
audio -> wav2vec2-base mean/std embedding
                 |
   Ridge | RBF-SVR | PCA + HistGradientBoosting  (5-fold CV)
                 |
   weighted blend, clipped to [0, 5]  ->  submission.csv
```

1. **Preprocessing:** audio loaded as mono, 16 kHz. Transcripts are cached to `transcripts.csv`, and the cache is reused only if its file list matches exactly.
2. **Features:** vocabulary size and lexical diversity, sentence-length statistics, repetition, filler words and speaking rate; GPT-2 per-token likelihood statistics (broken syntax is less probable); `all-mpnet-base-v2` transcript embeddings; `wav2vec2-base` audio embeddings.
3. **Models:** Ridge (all features), SVR (hand-crafted + GPT-2 + text embedding), PCA + HistGradientBoosting (all features).
4. **Evaluation:** RMSE and Pearson correlation, with scatter, residual, train-vs-CV and feature-correlation plots in the notebook.

Strongest single features: `n_unique` (r = 0.54), `repeat_bigram_ratio` (r = -0.35), `ttr` (r = 0.25).

## Files

| File | Purpose |
|------|---------|
| `SHL_Grammar_Scoring_final.ipynb` | Full pipeline, results, plots and written report |
| `submission.csv` | Predictions for the 216 files in `test.csv` (`filename`, `label`) |
| `transcripts.csv` | Cached Whisper transcripts (created on first run) |

## How to run

1. Open the notebook on Kaggle with the competition data attached, **Internet ON** and a **GPU**.
2. Set `ROOT` in the setup cell if your data folder differs. The default is `/kaggle/input/competitions/shl-hiring-assessment-2026`.
3. Run all cells. Transcription and audio embeddings are the slowest steps.
4. `submission.csv` is written to the working directory.

Python packages: `torch`, `transformers`, `librosa`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib`, `seaborn`.

## Notes and caveats

- The same file names (for example `audio_1.wav`) exist in both the train and test folders, so audio is looked up separately per split. Merging by file name alone duplicates rows and misaligns features and labels.
- `sample_submission.csv` lists 204 names, only 25 of which are in `test.csv`. It is used only as a format reference; predictions are written for the 216 files in `test.csv`.
- 37 training clips have a score of 0, which is outside the 1-5 rubric.
- Whisper can silently correct grammar mistakes, which may hide errors from the text features.

## Rules compliance

Only pretrained models (Whisper, GPT-2, MPNet, wav2vec2) are used, as the competition rules allow. No external datasets are used.

## Possible improvements

- A larger ASR model (`whisper-medium`).
- Fine-tuning a transformer (for example DeBERTa) on the transcripts, or an LLM-based rubric scorer.
- Tuning SVR (`C`, `epsilon`), which received zero weight at its default settings.
- Seed and fold averaging to reduce variance on a small dataset.
