# Kaggle EMNIST Letters data

Source: [crawford/emnist](https://www.kaggle.com/datasets/crawford/emnist), used by the public Kaggle kernel
[achintyatripathi/emnist-letter-dataset-97-9-acc-val-acc-91-78](https://www.kaggle.com/code/achintyatripathi/emnist-letter-dataset-97-9-acc-val-acc-91-78).
The dataset is published as CC0.

The downloaded training CSV contains all 26 labels (88,800 rows). The downloaded
test CSV contains only labels 1 through 19 (14,800 rows), so it is incomplete
and is not used for model validation. The training script creates a
stratified validation split from the complete training CSV instead.

Train the optional letters-only helper from the backend directory:

```powershell
python -m scripts.train_emnist_letters
```

The script writes `app\trained_model\emnist_letters.pt`. The application uses
this as a high-confidence letters-only fallback; it does not replace the
existing digits-and-letters 62-class model. Isolated-character validation does
not guarantee accurate transcription of complete handwritten notes.
