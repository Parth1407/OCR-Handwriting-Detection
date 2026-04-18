# Handwritten Text Recognition

This project implements a Handwritten Text Recognition pipeline using a Convolutional Recurrent Neural Network (CRNN) with Connectionist Temporal Classification (CTC) loss. It demonstrates a computer vision application combined with sequence modeling (NLP/seq2seq context). 

It was originally designed to work with the **IAM Handwritten Forms Dataset**, but it also includes a module to generate synthetic data for rapid prototyping and testing.

## Demo

![Streamlit app screenshot](screenshot.png)

## Features
- **CNN-LSTM Architecture**: CNN for image feature extraction, and Bidirectional LSTM for sequence context interpretation.
- **Data Pipeline**: A custom PyTorch `Dataset` that can automatically load IAM dataset or self-generated sample data.
- **Streamlit App**: A simple but elegant user interface to upload hand-written images and get the text recognized via the trained model in real-time.

## Project Structure
```
.
├── app.py                     # Streamlit frontend app
├── generate_sample_data.py    # Generates a synthetic dataset to test the pipeline out-of-the-box
├── requirements.txt           # Project dependencies
├── README.md                  # Project instructions
├── src/
│   ├── config.py              # Central configurations (hyperparameters, model dims, letters)
│   ├── dataset.py             # Custom Dataset and parsing logic for IAM or dummy data
│   ├── model.py               # CRNN Implementation
│   └── train.py               # Training loop with CTC loss
├── data/                      # Dataset folder (where images/ and words.txt reside)
└── models/                    # Where trained models (.pth) are exported
```

## Getting Started

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare Dataset**
   - **Option A (Quick Start):** Generate dummy handwritten data. Run:
     ```bash
     python generate_sample_data.py
     ```
   - **Option B (IAM Dataset):**
     1. Download the IAM Words Dataset from Kaggle or the official site.
     2. Extract it. Move the `words.txt` into `data/words.txt` and the `words/` image directory into `data/images/`.

3. **Train the Model**
   Once you have the data in the `data/` folder, run the training pipeline:
   ```bash
   python src/train.py
   ```
   *Note: Using a GPU can significantly speed up the training process!*

4. **Run the App**
   After the model is trained (`can be found at models/crnn_model.pth`), start the streamlit app to test it:
   ```bash
   streamlit run app.py
   ```

## What’s included (GitHub-ready)

This folder is meant to be pushed to GitHub **without large datasets**:

- **Included**: app + training code (`app.py`, `src/`), `requirements.txt`, `generate_sample_data.py`, `screenshot.png`
- **Not included**: dataset archives / extracted datasets (see `data/README.md`)
- **Model weights**: not included by default. Train locally to produce `models/crnn_model.pth` (the app shows a warning until this exists).

## Key Learnings demonstrated
- Managing computer vision input with sequence output
- Using recurrent layers (`nn.LSTM`) on top of spatial representations
- CTC Loss utility for unaligned seq2seq pairing (length of output text vs. length of CNN visual chunks)
