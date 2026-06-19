import { initializeApp } from "https://www.gstatic.com/firebasejs/9.6.0/firebase-app.js";
import { getFirestore } from "https://www.gstatic.com/firebasejs/9.6.0/firebase-firestore.js";

let intervalId;
let recognition;
let isRecording = false;

// waveform
let audioContext, analyser, microphone, dataArray, animationId;

// Firebase
const firebaseConfig = {
  apiKey: "AIzaSy...",
  authDomain: "speech-38f25.firebaseapp.com",
  projectId: "speech-38f25",
};

const app = initializeApp(firebaseConfig);
const db = getFirestore(app);

// ================= WAVE =================

async function startWaveform() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

  audioContext = new AudioContext();
  analyser = audioContext.createAnalyser();

  microphone = audioContext.createMediaStreamSource(stream);
  microphone.connect(analyser);

  analyser.fftSize = 2048;
  dataArray = new Uint8Array(analyser.fftSize);

  drawWave();
}

function drawWave() {
  const canvas = document.getElementById("waveform");
  const ctx = canvas.getContext("2d");

  function draw() {
    animationId = requestAnimationFrame(draw);

    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;

    analyser.getByteTimeDomainData(dataArray);

    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.beginPath();

    let sliceWidth = canvas.width / dataArray.length;
    let x = 0;

    for (let i = 0; i < dataArray.length; i++) {
      let v = dataArray[i] / 128.0;
      let y = (v * canvas.height) / 2;

      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);

      x += sliceWidth;
    }

    ctx.strokeStyle = "#00f7ff";
    ctx.stroke();
  }

  draw();
}

function stopWaveform() {
  cancelAnimationFrame(animationId);
  if (microphone) microphone.disconnect();
  if (audioContext) audioContext.close();
}

// ================= RECORD =================

function startRecording() {
  fetch('/start_recording');
  intervalId = setInterval(updatePrediction, 300);

  startWaveform();

  recognition = new webkitSpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.start();
}

function stopRecording() {
  recognition.stop();
  fetch('/stop_recording');

  clearInterval(intervalId);
  stopWaveform();
}

// ================= BUTTON =================

document.getElementById('recordButton').addEventListener('click', function () {

  if (!isRecording) {
    isRecording = true;

    document.getElementById('recordButton').textContent = 'Stop Recording';

    document.getElementById('emotionsDisplay').style.display = 'none';
    document.getElementById('audioPlayer').style.display = 'none';

    startRecording();

  } else {
    isRecording = false;

    document.getElementById('recordButton').textContent = 'Start Recording';

    stopRecording();

    document.getElementById('prediction').innerText = "Analyzing...";

    setTimeout(fetchPrediction, 2000);
  }
});

// ================= FINAL RESULT =================

function fetchPrediction() {
  fetch('/predict')
    .then(res => res.json())
    .then(data => {

      document.getElementById('emotionsDisplay').style.display = 'block';

      document.getElementById('prediction').innerText =
        'Final Predicted Emotion: ' + data.prediction;

      document.getElementById('emoji').innerHTML =
        convertEmotionToEmoji(data.prediction);

      displayAudio();
    });
}

// ================= AUDIO =================

function displayAudio() {
  const audioPlayer = document.getElementById('audioPlayer');
  audioPlayer.src = "/static/recorded_audio.wav?" + Date.now();
  audioPlayer.style.display = "block";
}

// ================= PARTIAL =================

function updatePrediction() {
  fetch('/static/predictions.txt')
    .then(res => res.text())
    .then(data => {
      document.getElementById('prediction').innerText =
        'Partial Emotion: ' + data;
    });
}

// ================= EMOJI =================

function convertEmotionToEmoji(e) {
  return {
    neutral: "😐",
    happy: "😊",
    sad: "😢",
    angry: "😠",
    fear: "😨",
    disgust: "🤢"
  }[e] || "";
}

// ================= UPLOAD =================

const fileInput = document.getElementById('audioFileInput');
const analyzeButton = document.getElementById('analyzeButton');
const audioPlayerInput = document.getElementById('audioPlayerInput');
const selectedFileName = document.getElementById('selectedFileName');

fileInput.addEventListener('change', function () {
  if (fileInput.files.length > 0) {
    const file = fileInput.files[0];

    selectedFileName.style.display = 'block';
    selectedFileName.textContent = 'Selected file: ' + file.name;

    audioPlayerInput.src = URL.createObjectURL(file);
    audioPlayerInput.style.display = 'block';

    analyzeButton.style.display = 'block';
  }
});

analyzeButton.addEventListener('click', function () {
  const file = fileInput.files[0];

  if (!file) {
    alert("Please select a file!");
    return;
  }

  console.log("File selected:", file);

  document.getElementById('prediction').innerText = "Analyzing...";
  document.getElementById('emotionsDisplay').style.display = 'block';

  const formData = new FormData();
  formData.append('audio', file);

  fetch('/predictFile', {
    method: 'POST',
    body: formData
  })
  .then(res => {
    console.log("Response status:", res.status);
    return res.json();
  })
  .then(data => {
    console.log("Server response:", data);

    document.getElementById('prediction').innerText =
      'Emotion: ' + data.prediction;

    document.getElementById('emoji').innerText =
      convertEmotionToEmoji(data.prediction);
  })
  .catch(error => {
    console.error("ERROR:", error);
    alert("Something went wrong!");
  });
});
// ================= MODE SWITCH =================

const recordModeBtn = document.querySelector(".record-btn");
const uploadModeBtn = document.querySelector(".upload-btn");

recordModeBtn.addEventListener("click", function () {
  document.getElementById('recordButton').style.display = 'inline-block';

  // hide upload
  fileInput.style.display = 'none';
  analyzeButton.style.display = 'none';
  audioPlayerInput.style.display = 'none';
  selectedFileName.style.display = 'none';

  // reset result
  document.getElementById('emotionsDisplay').style.display = 'none';
  document.getElementById('audioPlayer').style.display = 'none';
});

uploadModeBtn.addEventListener("click", function () {
  document.getElementById('recordButton').style.display = 'none';

  // show upload
  fileInput.style.display = 'inline-block';

  // reset result
  document.getElementById('emotionsDisplay').style.display = 'none';
  document.getElementById('audioPlayer').style.display = 'none';
});