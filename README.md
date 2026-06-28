# 🧠 VeriShield AI – Digital Lie & Stress Analyzer

VeriShield AI is an advanced, multimodal forensic and cognitive stress analysis web application. The system combines **Computer Vision**, **Acoustic Signal Processing**, **Keystroke Dynamics**, and **Deep Multi-modal Fusion** (using the custom PyTorch **CSAM-Net** architecture) to evaluate stress indices and deception probabilities in real time.

It is designed for online interviews, security verifications, forensic testing, and cognitive load monitoring.

---

## 🚀 Key Features

1. **Facial Micro-Expression & Physiological Analysis**:
   - OpenCV face, eye, and smile cascade trackers.
   - Keras CNN classifier identifying 5 emotions (Anger, Fear, Happy, Sad, Neutral) to map facial stress.
   - **rPPG (Remote Photoplethysmography)** heart rate estimation based on face green-channel pixel fluctuations.
   - **Blink Rate tracker** mapping temporal eye closing instances.

2. **Vocal Stress & Speech Hesitation**:
   - Random Forest model classifying vocal stress using Mel-frequency cepstral coefficients (MFCCs).
   - Tone variation indexing using pitch standard deviation ($F_0$ jitter).
   - Energy envelope silence tracking to count hesitations, silent intervals, and calculate speaking rate.

3. **Typing Dynamics (Keystroke Dynamics)**:
   - Tracks keyboard hold times (duration key is pressed) and flight times (duration between key presses).
   - Random Forest model classifying typing stress levels.
   - Monitors typing WPM and deletion error rates.

4. **CSAM-Net Cross-Modal Fusion Engine**:
   - **Multi-Head Cross-Attention (MHCA)** fusing text semantics onto voice frame vectors.
   - **Contrastive Mismatch Loss** calculating spoken text vs vocal acoustic contradictions.
   - **PCGrad (Projected Gradient Surgery)** optimizer protecting models from multi-task gradient interference.

5. **Glassmorphism Interactive UI**:
   - Mock Interview interrogation terminal.
   - Real-time webcam scanning lasers overlay and audio recorder waves.
   - Dual gauge displays (Stress & Deception), Chart.js timelines, and Box Breathing guide.

---

## 📂 Project Structure

```text
VeriShield-Polygraph/
├── app.py                  # Flask server and web routes
├── models.py               # PyTorch CSAM-Net, attention, & PCGrad modules
├── stress_detector.py      # Facial, vocal, typing, & fusion detectors
├── model_trainer.py        # Dataset simulators and model trainers
├── requirements.txt        # Package dependencies
├── README.md               # User manual
├── models/                 # Serialized model folders
│   ├── face_cnn.keras      # Facial emotion CNN
│   ├── voice_classifier.pkl# Vocal Random Forest model
│   ├── typing_classifier.pkl# Typing Random Forest model
│   └── csam_net.pth        # CSAMNet PyTorch weights
├── templates/
│   └── index.html          # Web interface
└── static/
    ├── css/
    │   └── style.css       # Premium style sheet
    └── js/
        └── main.js         # Webcam, mic recorders, keystroke timing, & UI controller
```

---
## 🏗️ System Architecture

```text
                              Raw Audio Input
                                     │
          ┌──────────────────────────┴──────────────────────────┐
          ▼                                                     ▼

   Acoustic Branch                                       Linguistic Branch
  (HuBERT Embeddings)                                   (Real-Time ASR)
          │                                                     │
          ▼                                                     ▼

  Prosodic Tracking                                  DeBERTa Classifier
(F0 • Jitter • Shimmer)                        (Pronouns • Stalling)
          │                                                     │
          └──────────────────────────┬───────────────────────────┘
                                     ▼

                    Cross-Modal Cross-Attention
               (Acoustic Features ↔ Linguistic Tokens)
                                     │
                                     ▼

                Gradient Surgery Optimization (PCGrad)
                  (Resolves Inter-Task Gradient Conflicts)
                                     │
                                     ▼

                 Contrastive Misalignment Loss
                      │
                      └────────► Contradiction Index
                                     │
                                     ▼

                     Final Deception Probability
```
## 📸 UI Sceenshots 
<img width="969" height="478" alt="Screenshot 2026-06-28 at 1 24 03 PM" src="https://github.com/user-attachments/assets/d20ab00c-191d-42cf-bd40-ce81d12bef5a" />
<img width="966" height="520" alt="Screenshot 2026-06-28 at 1 24 26 PM" src="https://github.com/user-attachments/assets/a32442fc-762d-496a-9129-87d74c1d262f" />


## ⚙️ Installation & Execution

### 1. Prerequsite Software
- Python 3.10 to 3.13
- FFMPEG installed and added to the system PATH (required by Librosa to decode audio clips).

### 2. Set Up Virtual Environment
Clone or extract the directory, navigate to the folder, and run:
```bash
# Create environment
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate on Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### 4. Train the Models
To initialize the models (Face CNN, Voice RF, Typing RF, and CSAM-Net) on simulated datasets matching RAVDESS, FER-2013, and CMU benchmarks:
```bash
python model_trainer.py
```
This will compile and save the models inside the `models/` folder.

### 5. Run the Server
```bash
python app.py
```
Open your browser and navigate to:
**[http://localhost:8080](http://localhost:8080)**

---

## 🔬 Late Decision Fusion Math

The polygraph outputs are computed using late fusion weights:
\[\text{Fused Stress} = 0.20 \cdot S_{\text{face}} + 0.25 \cdot S_{\text{voice}} + 0.15 \cdot S_{\text{typing}} + 0.15 \cdot S_{\text{physio}} + 0.25 \cdot S_{\text{deception}}\]

Where:
- \(S_{\text{face}}\): Facial stress from CNN.
- \(S_{\text{voice}}\): Vocal stress from MFCCs.
- \(S_{\text{typing}}\): Keystroke stress.
- \(S_{\text{physio}}\): Heart rate fluctuation and blink frequency.
- \(S_{\text{deception}}\): Semantic-acoustic contradiction index from CSAM-Net.

---

## 👩‍💻 License
Academic and research usage. Built by Trisha Basak.
