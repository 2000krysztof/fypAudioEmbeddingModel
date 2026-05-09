# Audio-to-Word Embedding Mapping

This project implements a pipeline to train a neural network that maps raw audio signals (Mel spectrograms) directly into a semantic word embedding space. By using contrastive learning, the model learns to associate specific audio patterns with their corresponding semantic representations.

## Project Overview

The core idea is to bypass traditional Speech-to-Text (STT) and text embedding steps by training an LSTM-based model to predict the semantic embedding of a word directly from its audio. This allows for applications like semantic search in audio without explicit transcription.

## Pipeline & Notebooks

The project is organized into a sequential pipeline:

### 1. Data Preparation & Alignment
**File:** `get_time_stamps.ipynb`
- **Purpose:** Pre-processes the LibriSpeech dataset.
- **Action:** Uses the **Montreal Forced Aligner (MFA)** to generate word-level timestamps (`TextGrid` files) for the audio clips.
- **Output:** A structured `data/` directory containing FLAC files and their corresponding alignment data.

### 2. Embedding Generation
**File:** `add_vector_embeddings.ipynb`
- **Purpose:** Generates semantic labels for the aligned audio.
- **Action:** Uses `SentenceTransformer` (`all-MiniLM-L6-v2`) to compute vector embeddings for each aligned word.
- **Output:** `word_embeddings.json` files containing timestamps and their associated semantic vectors.

### 3. Model Training
**File:** `train.ipynb`
- **Purpose:** Trains the mapping model.
- **Architecture:** An **LSTM-based neural network** that takes Mel spectrogram sequences as input.
- **Loss Function:** **Contrastive Learning (InfoNCE-like)**, which encourages the model to produce embeddings close to the ground-truth semantic vectors and far from others in the batch.
- **Output:** Trained model checkpoints in the `model/` directory.

### 4. Real-time Evaluation
**File:** `eval.ipynb`
- **Purpose:** Tests the model's performance in a live setting.
- **Features:**
    - Uses `sounddevice` for real-time microphone input.
    - Uses `pygame` to visualize similarities between the live audio stream and a "word bank".
    - Allows for dynamic "word bank" updates to compare live speech against specific target words.

### 5. Training Visualization
**File:** `visualize.ipynb`
- **Purpose:** Analyzes training performance.
- **Action:** Parses training logs and generates loss curves (saved as `loss_curve.png`).

## Model Architecture

The model uses a multi-layer LSTM to capture the temporal dependencies of audio features:
- **Input:** Mel Spectrogram (64 bins, 128 hop length).
- **Hidden Layers:** 2 LSTM layers (256 units).
- **Output:** Linear layer mapping to a 384-dimensional semantic space (matching `all-MiniLM-L6-v2`).

## Requirements

The project requires the following Python packages:
- `torch` & `torchaudio`
- `sentence-transformers`
- `praatio` (for TextGrid processing)
- `sounddevice` (for live evaluation)
- `pygame` (for visualization)
- `matplotlib`
- `numpy`

Additionally, the **Montreal Forced Aligner (MFA)** must be installed and configured to run the alignment step.

## Dataset
This project is designed to work with the **LibriSpeech** dataset (specifically `train-clean-100`).
