# Ignore warnings
import os
import time
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
import logging
# Set TensorFlow logging level to suppress warnings
tf.get_logger().setLevel(logging.ERROR)

# Import necessary libraries
import os
import librosa
from flask import Flask, render_template, jsonify, request, redirect
from flask_cors import CORS  # pip install flask_cors
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import json
from datetime import datetime
import numpy as np
import pyaudio
import wave
from threading import Thread
from pydub import AudioSegment,effects
AudioSegment.converter = r"C:\AI\ffmpeg-8.0.1-essentials_build\ffmpeg-8.0.1-essentials_build\bin\ffmpeg.exe"
  
from keras.models import load_model
import speech_recognition as sr # pip install SpeechRecognition

# Create the Flask app
app = Flask(__name__)
CORS(app)

# Load the model
model = load_model('model_new.h5', compile=False)

# Define the folder path where you want to save the file
folder_path = r"static"
# Specify the full path of the file
file_path = os.path.join(folder_path, "predictions.txt")

# Global variable to control recording state
is_recording = False

# Define final_prediction as a global variable
final_prediction = None


# Function to preprocess audio
def preprocess_audio(file):
    audio = AudioSegment.from_file(file, format="wav")

    samples = np.array(audio.get_array_of_samples(), dtype='float32')

    trimmed, _ = librosa.effects.trim(samples, top_db=25)

    if len(trimmed) >= 180000:
        padded = trimmed[:180000]
    else:
        padded = np.pad(trimmed, (0, 180000 - len(trimmed)), 'constant')

    return padded

# Function to decode emotion label
def decode_emotion(label):
    emotion_dict = {
        0: 'neutral',
        1: 'happy',
        2: 'sad',
        3: 'angry',
        4: 'fear',
        5: 'disgust'
    }
    return emotion_dict.get(label, 'Calm')


# Function to extract features from audio
def extract_features(audio_data):
    zcr = librosa.feature.zero_crossing_rate(audio_data, frame_length=2048, hop_length=512)
    rms = librosa.feature.rms(y=audio_data, frame_length=2048, hop_length=512)
    mfccs = librosa.feature.mfcc(y=audio_data, sr=22050, n_mfcc=13, hop_length=512)
    return zcr, rms, mfccs


def preprocess_audio_chunk(audio_data):
    # Trim silence from the audio waveform
    trimmed, _ = librosa.effects.trim(audio_data, top_db=25)

    # Ensure the length is at most 180000 samples
    max_length = 180000
    if len(trimmed) >= max_length:
        padded = trimmed[:max_length]  # Trim if longer
    else:
        # Pad with zeros if shorter
        padded = np.pad(trimmed, (0, max_length - len(trimmed)), 'constant')

    return padded


def real_time_prediction(audio_data):
    # Preprocess the uploaded audio
    audio_data = preprocess_audio_chunk(audio_data)

    # Extract features from the chunk
    zcr, rms, mfccs = extract_features(audio_data)

    # Reshape features to match the model input shape
    zcr = zcr.T.reshape(-1, 352, 1)
    rms = rms.T.reshape(-1, 352, 1)
    mfccs = mfccs.T.reshape(-1, 352, 13)

    # Concatenate features
    features_concat = np.concatenate((zcr, rms, mfccs), axis=-1)

    # Make prediction using the model
    predictions = model.predict(features_concat)
    predicted_class = np.argmax(predictions)

    # Decode predicted class to emotion label
    prediction = decode_emotion(predicted_class)

    return prediction


# Function to record audio in real-time
def record_audio(filename, chunk_size=16384):
    global is_recording
    global final_prediction
    CHUNK = chunk_size
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 44100 #96000

    audio = pyaudio.PyAudio()

    stream = audio.open(format=FORMAT, channels=CHANNELS,
                        rate=RATE, input=True,
                        frames_per_buffer=CHUNK)

    frames = []

    print("Recording...")

    while is_recording:
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)

        # Convert audio data to floating-point format
        audio_data = np.frombuffer(data, dtype=np.int16).astype(np.float32)

        prediction = real_time_prediction(audio_data)

        print("Partial emotion:", str(prediction))
        # Open the file in write mode to overwrite its contents
        with open(file_path, "w") as predictions_file:
            if prediction:
              predictions_file.write(str(prediction))
            else:
              predictions_file.write("listening...")

    print("Recording stopped.")

    stream.stop_stream()
    stream.close()
    audio.terminate()

    # Convert all recorded audio data to a single numpy array
    audio_data = np.frombuffer(b''.join(frames), dtype=np.int16).astype(np.float32)

    final_prediction = real_time_prediction(audio_data)

    print("Final Prediction without .wav file:", final_prediction)

    # Save the .wav file to folder
    temp = 'static/recorded_audio.wav'
    wf = wave.open(temp, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(audio.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    print(f"{filename} was successfully saved to static.")

    return filename


# -------------------- PAGE ROUTES --------------------

# MAIN PAGE (WELCOME PAGE)
@app.route('/')
def home():
    return render_template('home_page.html')


# LOGIN PAGE
@app.route('/login')
def login():
    return render_template('login.html')


# REGISTER PAGE
@app.route('/register')
def register():
    return render_template('register.html')


# DASHBOARD (YOUR MAIN SYSTEM)
@app.route('/dashboard')
def dashboard():
    return render_template('index.html')


# Flask route to start recording
@app.route('/start_recording', methods=['GET'])
def start_recording():
    global is_recording
    is_recording = True

    with open(file_path, "w") as predictions_file:
        # Write the prediction to the file
        predictions_file.write("\n")

    # Delete any previous recording
    recording_path = 'static/recorded_audio.wav'
    # Check if the file exists before attempting to delete it
    if os.path.exists(recording_path):
        # Delete the file using os.remove()
        os.remove(recording_path)
        print(f"File '{recording_path}' deleted successfully.")
    else:
        print(f"File '{recording_path}' does not exist.")

    # Start recording audio
    audio_filename = 'recorded_audio.wav'
    t = Thread(target=record_audio, args=(audio_filename,))
    t.start()
    return jsonify({'message': 'Recording started'})


# Flask route to stop recording
@app.route('/stop_recording', methods=['GET'])
def stop_recording():
    global is_recording
    is_recording = False  # Set is_recording flag to False to stop recording
    return jsonify({'message': 'Recording stopped'})


# Flask route to stop recording
@app.route('/predict', methods=['GET'])
def predict():
    global final_prediction
    
    time.sleep(1)  # wait for recording to finish
    
    prediction = final_prediction if final_prediction else "No voice detected"
    final_prediction = None
    audio_path = "/static/recorded_audio.wav"
    print('Final Prediction:', prediction)
    
    with open('final_emotion.txt', 'w') as f:
      f.write(str(prediction))
    
    return jsonify({'message': 'Recording stopped', 'prediction': str(prediction)})


# Flask route to analyze the audio file
@app.route('/predictFile', methods=['POST'])
def predictFile():
    # Check if 'audio' file is present in the request
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'})

    audio_data = request.files['audio']
    print("Received file:", audio_data.filename)
    if audio_data.filename == '':
        return jsonify({'error': 'No selected file'})

    # Preprocess the uploaded audio
    audio_data = preprocess_audio(audio_data)

    # Extract features (ZCR, RMS, MFCCs)
    zcr, rms, mfccs = extract_features(audio_data)

    # Reshape features to match the model input shape
    zcr = zcr.T.reshape(-1, 352, 1)
    rms = rms.T.reshape(-1, 352, 1)
    mfccs = mfccs.T.reshape(-1, 352, 13)

    # Concatenate features
    features = np.concatenate((zcr, rms, mfccs), axis=-1)

    # Make predictions using the model
    predictions = model.predict(features)
    predicted_class = np.argmax(predictions)

    # Decode predicted class to emotion label
    prediction = decode_emotion(predicted_class)

    print('Final Prediction:', prediction)
    return jsonify({
    'message': 'Audio processed',
    'prediction': str(prediction)
})

# Flask route to transcribe the audio file
@app.route('/transcribeFile', methods=['POST'])
def transcribeFile():
    # Check if 'audio' file is present in the request
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'})

    audio_data = request.files['audio']
    if audio_data.filename == '':
        return jsonify({'error': 'No selected file'})

    # Initialize recognizer class
    r = sr.Recognizer()
    # audio object
    audio = sr.AudioFile(audio_data)
    # read audio object and transcribe
    with audio as source:
        audio = r.record(source)
        result = r.recognize_google(audio)

    print('Transcribed Audio: ', result)
    return jsonify({'message': 'Transcription finished', 'transcription': str(result)})


# Flask route for logout
@app.route('/logout')
def logout():
    return redirect('/login')

# Flask route for Admin Panel
@app.route('/admin')
def admin():
    users_data = []
    users_file = 'users.json'
    if os.path.exists(users_file):
        try:
            with open(users_file, 'r') as f:
                users_data = json.load(f)
            # Reverse list to show newest first
            users_data.reverse()
        except Exception as e:
            print("Error reading users.json:", str(e))
    
    return render_template('admin.html', users=users_data)

# Flask route to delete a user from the admin panel
@app.route('/delete_user', methods=['POST'])
def delete_user():
    data = request.get_json()
    if not data or 'email' not in data:
        return jsonify({'error': 'Email is required'}), 400

    user_email = data['email']
    try:
        users_file = 'users.json'
        if os.path.exists(users_file):
            with open(users_file, 'r') as f:
                users_data = json.load(f)
            
            # Filter out the user
            initial_count = len(users_data)
            users_data = [user for user in users_data if user['email'] != user_email]
            
            if len(users_data) < initial_count:
                with open(users_file, 'w') as f:
                    json.dump(users_data, f, indent=4)
                return jsonify({'message': 'User deleted successfully'})
            else:
                return jsonify({'error': 'User not found'}), 404
        return jsonify({'error': 'No users data found'}), 404
    except Exception as e:
        print("Error deleting user:", str(e))
        return jsonify({'error': str(e)}), 500



# Flask route to send custom welcome email
@app.route('/send_welcome_email', methods=['POST'])
def send_welcome_email():
    data = request.get_json()
    if not data or 'email' not in data:
        return jsonify({'error': 'Email is required'}), 400

    user_email = data['email']
    user_name = data.get('name', 'N/A')
    user_phone = data.get('phone', 'N/A')
    user_gender = data.get('gender', 'N/A')
    user_occupation = data.get('occupation', 'N/A')
    user_password = data.get('password', 'Not Provided')
    
    # Save user to users.json
    try:
        users_file = 'users.json'
        users_data = []
        if os.path.exists(users_file):
            with open(users_file, 'r') as f:
                users_data = json.load(f)
        
        # Check if user already exists to avoid duplicates (optional, but good practice)
        if not any(user['email'] == user_email for user in users_data):
            users_data.append({
                'email': user_email,
                'name': user_name,
                'phone': user_phone,
                'gender': user_gender,
                'occupation': user_occupation,
                'password': user_password,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            
            with open(users_file, 'w') as f:
                json.dump(users_data, f, indent=4)
    except Exception as e:
        print("Error saving to users.json:", str(e))
    
    # ==========================================
    # EMAIL CONFIGURATION (PLEASE UPDATE THESE)
    # ==========================================
    SENDER_EMAIL = "divya809597@gmail.com"
    # To get an app password for Gmail: 
    # Go to Google Account -> Security -> 2-Step Verification -> App passwords
    APP_PASSWORD = "qzlnwovahwjrrdsz" 
    
    if SENDER_EMAIL == "YOUR_EMAIL@gmail.com":
        return jsonify({'error': 'Email sender is not configured. Please update SENDER_EMAIL and APP_PASSWORD in final_app.py'}), 500

    try:
        # Create message
        msg = MIMEMultipart("alternative")
        msg['Subject'] = "Welcome to Our Application!"
        msg['From'] = SENDER_EMAIL
        msg['To'] = user_email

        # Create the HTML version of your message
        html = f"""\
        <html>
          <head></head>
          <body style="font-family: Arial, sans-serif; color: #333; line-height: 1.6;">
            <h2 style="color: #00c6ff;">Welcome to Speech Emotion Recognition, {user_name}!</h2>
            <p>We are thrilled to inform you that your registration was <strong>successful</strong>.</p>
            
            <h3 style="color: #243b55;">How to Login:</h3>
            <p>You can access your account at any time by visiting our Login Page.</p>
            <p>Simply enter your registered email (<strong>{user_email}</strong>) and the password you chose during registration: <strong>{user_password}</strong></p>

            <h3 style="color: #243b55;">What You Can Do in the App:</h3>
            <ul>
                <li><strong>Record Live Audio:</strong> Use your microphone to capture real-time speech.</li>
                <li><strong>Upload Audio Files:</strong> Upload pre-recorded speech files for analysis.</li>
                <li><strong>Detect Emotions:</strong> Our AI will analyze the voice and instantly detect emotions like Happy, Sad, Angry, or Neutral.</li>
            </ul>

            <p>We are excited to have you on board!</p>
            <br>
            <p>Best regards,<br>The Speech Emotion Recognition Team</p>
          </body>
        </html>
        """
        # Attach HTML content
        part2 = MIMEText(html, "html")
        msg.attach(part2)

        # Send the message via local SMTP server.
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.sendmail(SENDER_EMAIL, user_email, msg.as_string())
        server.quit()
        
        return jsonify({'message': 'Welcome email sent successfully'})

    except Exception as e:
        print("Error sending email:", str(e))
        return jsonify({'error': str(e)}), 500

# Flask route to resend welcome email to a specific user
@app.route('/resend_email', methods=['POST'])
def resend_email():
    data = request.get_json()
    if not data or 'email' not in data:
        return jsonify({'error': 'Email is required'}), 400
        
    target_email = data['email']

    # ==========================================
    # EMAIL CONFIGURATION (PLEASE UPDATE THESE)
    # ==========================================
    SENDER_EMAIL = "divya809597@gmail.com"
    APP_PASSWORD = "qzlnwovahwjrrdsz" 
    
    if SENDER_EMAIL == "YOUR_EMAIL@gmail.com":
        return jsonify({'error': 'Email sender is not configured. Please update SENDER_EMAIL and APP_PASSWORD in final_app.py'}), 500

    try:
        users_file = 'users.json'
        users_data = []
        if os.path.exists(users_file):
            with open(users_file, 'r') as f:
                users_data = json.load(f)
        
        # Find the specific user
        user = next((u for u in users_data if u['email'] == target_email), None)
        if not user:
            return jsonify({'error': 'User not found in admin panel.'}), 404

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)

        user_name = user.get('name', 'N/A')
        user_password = user.get('password', 'Not Provided')
        
        msg = MIMEMultipart("alternative")
        msg['Subject'] = "Welcome to Our Application!"
        msg['From'] = SENDER_EMAIL
        msg['To'] = target_email

        html = f"""\
        <html>
          <head></head>
          <body style="font-family: Arial, sans-serif; color: #333; line-height: 1.6;">
            <h2 style="color: #00c6ff;">Welcome to Speech Emotion Recognition, {user_name}!</h2>
            <p>We are thrilled to inform you that your registration was <strong>successful</strong>.</p>
            
            <h3 style="color: #243b55;">How to Login:</h3>
            <p>You can access your account at any time by visiting our Login Page.</p>
            <p>Simply enter your registered email (<strong>{target_email}</strong>) and the password you chose during registration: <strong>{user_password}</strong></p>

            <h3 style="color: #243b55;">What You Can Do in the App:</h3>
            <ul>
                <li><strong>Record Live Audio:</strong> Use your microphone to capture real-time speech.</li>
                <li><strong>Upload Audio Files:</strong> Upload pre-recorded speech files for analysis.</li>
                <li><strong>Detect Emotions:</strong> Our AI will analyze the voice and instantly detect emotions like Happy, Sad, Angry, or Neutral.</li>
            </ul>

            <p>We are excited to have you on board!</p>
            <br>
            <p>Best regards,<br>The Speech Emotion Recognition Team</p>
          </body>
        </html>
        """
        part2 = MIMEText(html, "html")
        msg.attach(part2)
        
        server.sendmail(SENDER_EMAIL, target_email, msg.as_string())
            
        server.quit()
        return jsonify({'message': f'Email sent successfully to {target_email}.'})

    except Exception as e:
        print("Error sending email:", str(e))
        return jsonify({'error': str(e)}), 500

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=True)
