project : speech emotion recognition

This project is a real-time Speech Emotion Recognition (SER) web application that predicts emotions from audio using an LSTM (Long Short-Term Memory) model. The application is built using four prominent datasets: CREMA-D, RAVDESS, SAVEE, and TESS.

Table of Contents

Introduction
Datasets
Model Architecture
Website Features
Installation
Usage
Contributing

Introduction

The Speech Emotion Recognition (SER) website is designed to identify and analyze human emotions based on speech input in real-time. It uses an LSTM-based deep learning model trained on multiple datasets to achieve high accuracy. The website provides an intuitive interface for users to interact with, allowing them to upload audio files or record their voices directly through the platform.

Datasets

The model is trained on the following datasets:

CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset.
RAVDESS: Ryerson Audio-Visual Database of Emotional Speech and Song.
SAVEE: Surrey Audio-Visual Expressed Emotion.
TESS: Toronto Emotional Speech Set.
These datasets encompass a wide range of emotions, including neutral, calm, happy, sad, angry, fearful, surprise, and disgust.

Model Architecture

The LSTM model was chosen due to its effectiveness in sequence prediction tasks, particularly in processing and analyzing audio signals over time. The model's architecture includes:

Preprocessing layers to normalize and extract features from audio signals.
LSTM layers for temporal sequence learning.
Fully connected dense layers for emotion classification.
Website Features
Real-Time Emotion Prediction: Users can record or upload their voice, and the website will predict the emotion in real-time.
Interactive Dashboard: A user-friendly interface that displays the detected emotion and confidence scores.
Multiple Language Support: The website can process speech in different languages.
Visualization Tools: Graphical representation of the emotion probabilities and audio waveform.
Installation
To run this project locally, follow these steps:

Clone the repository:

git clone https://github.com/yourusername/ser-website.git
cd ser-website
Install dependencies:

pip install -r requirements.txt
Download and prepare the datasets: Ensure the datasets (CREMA-D, RAVDESS, SAVEE, TESS) are available in the data/ directory.

Train the model (optional): If you wish to train the model from scratch:

python train_model.py
Run the website:

python app.py
Access the website: Open a browser and go to http://127.0.0.1:5000/.

Usage

Record Your Voice: Click on the 'Record' button to start capturing your voice through the microphone.
Upload Audio File: Use the upload feature to analyze pre-recorded audio files.
View Results: The detected emotion will be displayed with an emoji for better visualization.
Contributing
[recorded_audio.wav](https://github.com/user-attachments/files/29142467/recorded_audio.wav)



[model_training_20260423194923.py](https://github.com/user-attachments/files/29142456/model_training_20260423194923.py)
[model_training_20260423194922.py](https://github.com/user-attachments/files/29142454/model_training_20260423194922.py)
[model_training_20260423194841.py](https://github.com/user-attachments/files/29142449/model_training_20260423194841.py)
[model_evaluate_20260423195615.py](https://github.com/user-attachments/files/29142448/model_evaluate_20260423195615.py)
[model_evaluate_20260423194920.py](https://github.com/user-attachments/files/29142446/model_evaluate_20260423194920.py)
[model_training.py](https://github.com/user-attachments/files/29142413/model_training.py)
[model_evaluate.py](https://github.com/user-attachments/files/29142404/model_evaluate.py)


Contributions are welcome! Please feel free to submit a Pull Request or report any issues.
