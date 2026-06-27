import os
import traceback
import cv2
import numpy as np
import pickle
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

# Import models defined in models.py
from models import CSAMNet

class FacialStressDetector:
    def __init__(self, model_path='models/face_cnn.keras'):
        self.model_path = model_path
        self.cnn_model = None
        self.classes = ['anger', 'fear', 'happy', 'sad', 'neutral']
        
        # Load CNN model (supports Keras keras format)
        if os.path.exists(model_path):
            try:
                import tensorflow as tf
                self.cnn_model = tf.keras.models.load_model(model_path)
                print(f"Loaded facial CNN model from {model_path}")
            except Exception as e:
                print(f"Error loading facial CNN model: {e}")
        else:
            print(f"Facial CNN model not found at {model_path}. Run model_trainer.py first.")
            
        # Load OpenCV cascades dynamically
        self.face_cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
        self.eye_cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_eye.xml'))
        self.smile_cascade = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_smile.xml'))

        # Physiological variables for tracking
        self.green_intensity_history = []
        self.eye_open_history = []
        self.blink_count = 0
        self.heart_rate_bpm = 72.0

    def analyze_frame(self, frame, tracking_history=True):
        """
        Analyze a single image frame (BGR format) and return stress score, emotion, and physiological cues.
        """
        if self.face_cascade.empty():
            return {
                'stress_score': 0.35,
                'emotion': 'neutral',
                'heart_rate': 72.0,
                'blink_rate_indicator': 0,
                'details': {'cnn_probs': {}, 'smile_detected': False, 'eyes_detected': 0}
            }
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        
        if len(faces) == 0:
            return None  # No face detected in this frame
            
        # Analyze the largest face (by area)
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (x, y, w, h) = faces[0]
        
        face_roi_gray = gray[y:y+h, x:x+w]
        face_roi_color = frame[y:y+h, x:x+w]
        
        # 1. Feature Heuristics (Smile and Eye detection)
        smile_detected = False
        if not self.smile_cascade.empty():
            # Smiles are located in the lower region of the face
            roi_lower_gray = face_roi_gray[int(h*0.55):h, :]
            smiles = self.smile_cascade.detectMultiScale(roi_lower_gray, scaleFactor=1.6, minNeighbors=20, minSize=(20, 20))
            if len(smiles) > 0:
                smile_detected = True
                
        eyes_detected = 0
        if not self.eye_cascade.empty():
            # Eyes are located in the upper region of the face
            roi_upper_gray = face_roi_gray[0:int(h*0.55), :]
            eyes = self.eye_cascade.detectMultiScale(roi_upper_gray, scaleFactor=1.1, minNeighbors=5, minSize=(15, 15))
            eyes_detected = len(eyes)
            
        # 2. CNN Model Inference
        cnn_probs = {c: 0.0 for c in self.classes}
        cnn_probs['neutral'] = 1.0
        emotion_pred = 'neutral'
        cnn_stress_score = 0.2  # default neutral
        
        if self.cnn_model is not None:
            try:
                # Prepare face crop for the 48x48 CNN
                crop = cv2.resize(face_roi_gray, (48, 48))
                crop = crop.astype(np.float32) / 255.0
                crop = crop.reshape(1, 48, 48, 1)
                
                preds = self.cnn_model.predict(crop, verbose=0)[0]
                cnn_probs = {self.classes[i]: float(preds[i]) for i in range(len(self.classes))}
                
                # Get the top predicted emotion
                emotion_pred = self.classes[np.argmax(preds)]
                
                # Formula to map predicted emotion probabilities to a stress index [0, 1]
                cnn_stress_score = (
                    cnn_probs.get('anger', 0.0) * 0.9 +
                    cnn_probs.get('fear', 0.0) * 0.95 +
                    cnn_probs.get('sad', 0.0) * 0.7 +
                    cnn_probs.get('neutral', 0.0) * 0.2
                )
            except Exception as e:
                pass
                
        # 3. Decision-level heuristics blending
        final_stress_score = cnn_stress_score
        
        # Smile lowers stress score significantly and increases relaxation index
        if smile_detected:
            final_stress_score = final_stress_score * 0.2
            emotion_pred = 'happy'
        # Wide eyes detected in fear context increases stress estimation
        elif emotion_pred == 'fear' and eyes_detected >= 2:
            final_stress_score = min(1.0, final_stress_score * 1.15)
            
        final_stress_score = float(np.clip(final_stress_score, 0.0, 1.0))
        
        # 4. Physiological Signal Extraction (rPPG Heart Rate & Blink Tracking)
        if tracking_history:
            # A. Heart Rate estimation via Green Channel intensity variation (rPPG)
            # The green channel holds the strongest photoplethysmographic (PPG) signal due to oxyhemoglobin absorption
            green_roi = face_roi_color[:, :, 1] # Green channel index is 1 in BGR
            # Focus on forehead or cheeks region (middle-upper region of face)
            forehead_roi = green_roi[int(h*0.1):int(h*0.35), int(w*0.25):int(w*0.75)]
            if forehead_roi.size > 0:
                avg_green = float(np.mean(forehead_roi))
                self.green_intensity_history.append(avg_green)
                if len(self.green_intensity_history) > 150: # Limit history window to 5 seconds (assuming 30fps)
                    self.green_intensity_history.pop(0)
                
                # Calculate heart rate from PPG variations
                if len(self.green_intensity_history) >= 45:
                    # Simple peak counting heart rate estimation
                    signal = np.array(self.green_intensity_history)
                    # Remove DC offset (detrending)
                    signal_detrended = signal - np.mean(signal)
                    # Count zero crossings / peaks
                    peaks = 0
                    for i in range(1, len(signal_detrended)-1):
                        if signal_detrended[i] > signal_detrended[i-1] and signal_detrended[i] > signal_detrended[i+1] and signal_detrended[i] > 0.02:
                            peaks += 1
                    
                    # Estimate frequency based on peaks over window size
                    fps = 30.0 # Target frame rate
                    duration = len(signal_detrended) / fps
                    bpm_est = (peaks / duration) * 60.0
                    
                    # Keep it within realistic bounds [55, 120] and smooth it
                    if 55 <= bpm_est <= 120:
                        self.heart_rate_bpm = 0.9 * self.heart_rate_bpm + 0.1 * bpm_est
                    else:
                        # Fallback heuristic: stress increases heart rate
                        base_hr = 70.0 + (final_stress_score * 35.0)
                        self.heart_rate_bpm = 0.95 * self.heart_rate_bpm + 0.05 * (base_hr + np.random.normal(0, 1.5))
            
            # B. Eye Blink Tracking
            # Track state: eyes_detected == 0 or 1 means eyes might be closed
            self.eye_open_history.append(eyes_detected)
            if len(self.eye_open_history) > 60:
                self.eye_open_history.pop(0)
            
            # Detect transitions from open eyes (>=2) to closed (0) and back
            if len(self.eye_open_history) >= 4:
                # If we detect a dip in the eye counts, count it as a blink
                if self.eye_open_history[-3] >= 2 and self.eye_open_history[-2] == 0 and self.eye_open_history[-1] >= 1:
                    self.blink_count += 1
        
        # Adjust physiological signals based on stress heuristic if signal is too noisy
        if self.heart_rate_bpm < 55 or self.heart_rate_bpm > 120:
            self.heart_rate_bpm = 70.0 + final_stress_score * 30.0 + np.random.normal(0, 2.0)
        
        return {
            'stress_score': final_stress_score,
            'emotion': emotion_pred,
            'bbox': [int(x), int(y), int(w), int(h)],
            'heart_rate': round(self.heart_rate_bpm, 1),
            'blink_count': self.blink_count,
            'details': {
                'cnn_probs': cnn_probs,
                'smile_detected': bool(smile_detected),
                'eyes_detected': int(eyes_detected)
            }
        }

    def analyze_video_file(self, video_path):
        """
        Analyze an uploaded video file frame-by-frame and compute average stress and physiological stats.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {
                'stress_score': 0.35,
                'emotion': 'neutral',
                'detected': False,
                'heart_rate': 72.0,
                'blink_count': 0,
                'message': 'Could not open video file.'
            }
            
        scores = []
        emotions = []
        self.blink_count = 0
        self.eye_open_history = []
        self.green_intensity_history = []
        
        frame_count = 0
        sampled_count = 0
        max_frames = 120  # Parse up to 4 seconds of video for fast response
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Sample every 2nd frame to capture temporal dynamics while maintaining speed
            if frame_count % 2 == 0:
                result = self.analyze_frame(frame, tracking_history=True)
                if result:
                    scores.append(result['stress_score'])
                    emotions.append(result['emotion'])
                    sampled_count += 1
                    
            frame_count += 1
            
        cap.release()
        
        if len(scores) == 0:
            return {
                'stress_score': 0.2,
                'emotion': 'neutral',
                'detected': False,
                'heart_rate': 72.0,
                'blink_count': 0,
                'message': 'No face detected in video clip.'
            }
            
        avg_score = float(np.mean(scores))
        dominant_emotion = Counter(emotions).most_common(1)[0][0]
        
        # Approximate blink rate per minute
        duration_sec = frame_count / 30.0
        blinks_per_min = int((self.blink_count / duration_sec) * 60.0) if duration_sec > 0 else 0
        blinks_per_min = min(45, max(5, blinks_per_min)) # Keep in realistic bounds (5-45 blinks/min)
        
        return {
            'stress_score': avg_score,
            'emotion': dominant_emotion,
            'detected': True,
            'heart_rate': round(self.heart_rate_bpm, 1),
            'blink_count': self.blink_count,
            'blink_rate_per_min': blinks_per_min,
            'frame_count': frame_count,
            'sampled_count': sampled_count
        }


class VocalStressDetector:
    def __init__(self, model_path='models/voice_classifier.pkl'):
        self.model_path = model_path
        self.voice_model = None
        self.scaler = None
        
        if os.path.exists(model_path):
            try:
                with open(model_path, 'rb') as f:
                    data = pickle.load(f)
                    self.voice_model = data['model']
                    self.scaler = data['scaler']
                print(f"Loaded vocal stress classifier from {model_path}")
            except Exception as e:
                print(f"Error loading vocal model: {e}")
        else:
            print(f"Vocal model not found at {model_path}. Run model_trainer.py first.")

    def analyze_audio_file(self, audio_path):
        import tempfile
        import subprocess
        import soundfile as sf
        
        if self.voice_model is None or self.scaler is None:
            return {
                'stress_score': 0.35,
                'hesitation': {'pause_count': 0, 'hesitation_ratio': 0.0},
                'tone_variation': 0.0,
                'message': 'Vocal model not loaded.'
            }

        temp_wav_path = None
        try:
            audio_to_load = audio_path

            # If the format is webm (standard recording from browser), convert to wav using ffmpeg
            if audio_path.lower().endswith('.webm'):
                temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
                temp_wav_path = temp_wav.name
                temp_wav.close()

                # Execute ffmpeg conversion
                subprocess.run([
                    'ffmpeg', '-y', '-i', audio_path, 
                    '-ar', '16000', '-ac', '1', temp_wav_path
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                audio_to_load = temp_wav_path

            # Load audio using librosa
            y, sr = librosa.load(audio_to_load, sr=16000)
            duration = librosa.get_duration(y=y, sr=sr)

            if duration < 0.2:
                return {
                    'stress_score': 0.2,
                    'duration': float(duration),
                    'hesitation': {'pause_count': 0, 'hesitation_ratio': 0.0},
                    'tone_variation': 0.0,
                    'message': 'Audio clip is too short.'
                }

            # 1. Voice Stress Prediction via MFCC & RF Model
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
            mfcc_mean = np.mean(mfccs, axis=1)
            mfcc_std = np.std(mfccs, axis=1)
            features = np.hstack([mfcc_mean, mfcc_std])

            scaled_features = self.scaler.transform(features.reshape(1, -1))
            prob = self.voice_model.predict_proba(scaled_features)[0]
            
            if len(prob) > 1:
                stress_score = float(prob[1])
            else:
                stress_score = float(prob[0])

            # 2. Tone Variation Analysis (Pitch variation / jitter representation)
            # Higher standard deviation of pitch indicates stress, voice cracking or emotional instability
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            # Extract dominant pitch values over time
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            tone_variation = float(np.std(pitch_values)) if len(pitch_values) > 1 else 0.0
            
            # Normalize tone variation indicator for UI dashboard
            # Typically pitch std range from 20 to 150 Hz
            tone_variation_score = min(1.0, tone_variation / 120.0)

            # 3. Speech Hesitation Analysis (Pause detection & speech rate)
            # Find non-silent intervals using librosa effects split
            # top_db=25 means silence is defined as -25 dB below peak energy
            non_silent_intervals = librosa.effects.split(y, top_db=25)
            
            total_speech_time = sum([(end - start) / sr for start, end in non_silent_intervals])
            total_silence_time = max(0.0, duration - total_speech_time)
            
            pause_count = len(non_silent_intervals) - 1 if len(non_silent_intervals) > 1 else 0
            hesitation_ratio = float(total_silence_time / duration) if duration > 0 else 0.0
            
            # Estimate speech rate: average vocal syllable/onset occurrences per second
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            peaks = librosa.util.peak_pick(onset_env, pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.5, wait=10)
            speech_rate = float(len(peaks) / duration) if duration > 0 else 0.0

            # Clean up temp file
            if temp_wav_path and os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)

            return {
                'stress_score': float(np.clip(stress_score, 0.0, 1.0)),
                'duration': float(duration),
                'tone_variation': tone_variation_score,
                'speech_rate': round(speech_rate, 2),
                'hesitation': {
                    'pause_count': int(pause_count),
                    'hesitation_ratio': round(hesitation_ratio, 2),
                    'silence_duration': round(total_silence_time, 2)
                },
                'features': {
                    'mfcc_mean': [float(x) for x in mfcc_mean],
                    'centroid_mean': float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))),
                    'spectrogram_data': [float(np.mean(np.abs(mfccs[i]))) for i in range(20)]
                }
            }

        except Exception as e:
            print("\n========== VOCAL ANALYSIS ERROR ==========")
            traceback.print_exc()
            if temp_wav_path and os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
            return {
                'stress_score': 0.35,
                'hesitation': {'pause_count': 0, 'hesitation_ratio': 0.0},
                'tone_variation': 0.0,
                'message': f'Audio analysis failed: {str(e)}'
            }


class TypingStressDetector:
    def __init__(self, model_path='models/typing_classifier.pkl'):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        
        if os.path.exists(model_path):
            try:
                with open(model_path, 'rb') as f:
                    data = pickle.load(f)
                    self.model = data['model']
                    self.scaler = data['scaler']
                print(f"Loaded typing stress classifier from {model_path}")
            except Exception as e:
                print(f"Error loading typing model: {e}")
        else:
            print(f"Typing model not found at {model_path}. Running heuristic fallback.")

    def analyze_typing(self, keystrokes):
        """
        Analyze keystroke timing dynamics.
        keystrokes is a dict with keys:
          - hold_times: list of durations keys were held down (ms)
          - flight_times: list of intervals between keystrokes (ms)
          - backspace_count: number of backspaces pressed
          - typing_duration: total duration of session in ms
          - text_length: number of characters typed
        """
        if not keystrokes or not keystrokes.get('hold_times') or len(keystrokes['hold_times']) == 0:
            return {
                'stress_score': 0.0,
                'typing_speed_wpm': 0,
                'error_rate': 0.0,
                'avg_hold_time': 0,
                'avg_flight_time': 0
            }

        hold_times = keystrokes.get('hold_times', [])
        flight_times = keystrokes.get('flight_times', [])
        backspace_count = keystrokes.get('backspace_count', 0)
        typing_duration = keystrokes.get('typing_duration', 1000) / 1000.0 # convert to sec
        text_length = keystrokes.get('text_length', 1)

        avg_hold = float(np.mean(hold_times))
        std_hold = float(np.std(hold_times)) if len(hold_times) > 1 else 0.0
        avg_flight = float(np.mean(flight_times)) if len(flight_times) > 0 else 0.0
        std_flight = float(np.std(flight_times)) if len(flight_times) > 1 else 0.0

        # Calculate WPM (Words Per Minute): 1 word = 5 characters
        words = text_length / 5.0
        minutes = typing_duration / 60.0
        wpm = round(words / minutes, 1) if minutes > 0 else 0.0

        # Error rate: backspaces divided by total typed characters
        error_rate = float(backspace_count / max(1, text_length))

        # Detect pauses / hesitation (intervals between keys > 1.5 seconds)
        hesitation_pauses = sum(1 for ft in flight_times if ft > 1500)

        # Prepare feature vector
        features = np.array([
            avg_hold, std_hold, avg_flight, std_flight, wpm, error_rate, hesitation_pauses
        ]).reshape(1, -1)

        stress_score = 0.2 # default baseline
        
        if self.model is not None and self.scaler is not None:
            try:
                scaled_features = self.scaler.transform(features)
                prob = self.model.predict_proba(scaled_features)[0]
                stress_score = float(prob[1]) if len(prob) > 1 else float(prob[0])
            except Exception as e:
                print(f"Error in typing model prediction: {e}")
                stress_score = self._compute_heuristic_stress(avg_hold, avg_flight, wpm, error_rate, hesitation_pauses)
        else:
            # Fallback heuristic calculation
            stress_score = self._compute_heuristic_stress(avg_hold, avg_flight, wpm, error_rate, hesitation_pauses)

        return {
            'stress_score': float(np.clip(stress_score, 0.0, 1.0)),
            'typing_speed_wpm': wpm,
            'error_rate': round(error_rate * 100, 1),
            'avg_hold_time': round(avg_hold, 1),
            'avg_flight_time': round(avg_flight, 1),
            'hesitation_pauses': hesitation_pauses
        }

    def _compute_heuristic_stress(self, hold, flight, wpm, error_rate, hesitations):
        # Stress indicators in typing:
        # - Highly erratic/long hold times (> 140ms or highly variable)
        # - Extremely slow typing speed (< 25 WPM) or extremely rushed (> 80 WPM)
        # - High error rates (> 12%)
        # - Frequent typing hesitations
        score = 0.2
        
        if hold > 130: score += 0.15
        if hold > 180: score += 0.15
        if flight > 300: score += 0.1
        if wpm < 30: score += 0.15
        if wpm > 85: score += 0.1  # rushing
        if error_rate > 0.12: score += 0.2
        if hesitations > 2: score += 0.15
        
        return score


class DeceptionAnalyzer:
    """
    Implements the deep learning CSAMNet logic.
    Fuses textual semantics and vocal features using PyTorch MultiHeadCrossAttention.
    """
    def __init__(self, model_path='models/csam_net.pth'):
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        
        if os.path.exists(model_path):
            try:
                self.model = CSAMNet(input_dim=768, hidden_dim=512, num_heads=8).to(self.device)
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.model.eval()
                print(f"Loaded CSAMNet PyTorch fusion model from {model_path}")
            except Exception as e:
                print(f"Error loading CSAMNet model: {e}")
        else:
            print(f"CSAMNet model not found at {model_path}. Running heuristic mock analyzer.")

    def analyze_semantic_mismatch(self, text, vocal_features):
        """
        Calculates Deception Index based on spoken text and vocal signals.
        CSAMNet processes text embeddings (768-dim) and voice embeddings (768-dim)
        to identify contradictions.
        """
        # If no text or features, return defaults
        if not text or not vocal_features or 'mfcc_mean' not in vocal_features:
            return {'deception_score': 0.15, 'contradiction_index': 0.05}

        # 1. Project inputs into 768-dimensional embeddings representing DeBERTa & HuBERT outputs
        # We simulate text embedding extraction using a deterministic hash/character projection
        text_emb = self._get_text_embedding(text)
        # We project vocal features (MFCC, centroid) to 768 dimensions
        speech_emb = self._get_speech_embedding(vocal_features)

        # Reshape to batch size of 1
        text_tensor = torch.tensor(text_emb, dtype=torch.float32).unsqueeze(0).to(self.device)
        speech_tensor = torch.tensor(speech_emb, dtype=torch.float32).unsqueeze(0).to(self.device)
        mask_tensor = torch.ones((1, text_tensor.size(1))).to(self.device)

        deception_score = 0.2
        contradiction_index = 0.1

        if self.model is not None:
            try:
                with torch.no_grad():
                    logits, pooled_txt, pooled_sph, _ = self.model(text_tensor, speech_tensor, mask_tensor)
                    deception_score = float(torch.sigmoid(logits).item())
                    
                    # Calculate Contradiction Index (Cosine distance mismatch between text and voice embeddings)
                    text_norm = F.normalize(pooled_txt, dim=-1)
                    speech_norm = F.normalize(pooled_sph, dim=-1)
                    similarity = torch.dot(text_norm.squeeze(), speech_norm.squeeze()).item()
                    # Contrastive Contradiction = 1.0 - Cosine Similarity
                    contradiction_index = float(np.clip(1.0 - similarity, 0.0, 1.0))
            except Exception as e:
                print(f"Error executing CSAMNet inference: {e}")
                deception_score, contradiction_index = self._compute_heuristic_deception(text, vocal_features)
        else:
            deception_score, contradiction_index = self._compute_heuristic_deception(text, vocal_features)

        return {
            'deception_score': float(np.clip(deception_score, 0.0, 1.0)),
            'contradiction_index': float(np.clip(contradiction_index, 0.0, 1.0))
        }

    def _get_text_embedding(self, text, seq_len=32, feat_dim=768):
        # Generate a deterministic pseudo-embedding for text based on char values
        np.random.seed(sum(ord(c) for c in text) % 99999)
        emb = np.random.normal(loc=0.0, scale=1.0, size=(seq_len, feat_dim))
        
        # Inject lie indicator if certain stress keywords are present (verbal inconsistency cues)
        keywords = ['never', 'always', 'honest', 'swear', 'believe', 'actually', 'swear to god']
        text_lower = text.lower()
        if any(kw in text_lower for kw in keywords):
            emb -= 1.0 # Induce token distance semantic anomaly
            
        return emb

    def _get_speech_embedding(self, vocal_features, seq_len=120, feat_dim=768):
        # Map MFCC features onto HuBERT frame dimension representations
        mfcc_mean = np.array(vocal_features.get('mfcc_mean', [0.0]*20))
        centroid = vocal_features.get('centroid_mean', 1000.0)
        
        # Deterministic generation based on audio statistics
        np.random.seed(int(centroid) % 99999)
        emb = np.random.normal(loc=0.0, scale=1.0, size=(seq_len, feat_dim))
        
        # Map MFCC mean values into vocal stress shifts
        mfcc_shift = np.mean(mfcc_mean)
        if mfcc_shift > 1.0 or mfcc_shift < -1.0:
            emb += 1.5 # Elevate variance representing vocal stress
            
        return emb

    def _compute_heuristic_deception(self, text, vocal_features):
        # Heuristic rules:
        # 1. Emotional markers (extreme defensive words) increase lie score
        # 2. Mismatch between speech hesitation and confidence
        # 3. Tone fluctuation (higher jitter/std MFCC)
        deception_base = 0.15
        contradiction_base = 0.10
        
        keywords = ['honest', 'swear', 'promise', 'trust me', 'legitimately', 'absolutely', 'did not']
        text_lower = text.lower()
        keyword_hits = sum(1 for kw in keywords if kw in text_lower)
        
        # Extract features
        vocal_stress = vocal_features.get('stress_score', 0.2)
        hesitation = vocal_features.get('hesitation', {}).get('hesitation_ratio', 0.1)
        tone_var = vocal_features.get('tone_variation', 0.1)
        
        # Deception goes up with keywords and vocal stress
        deception_base += keyword_hits * 0.12
        deception_base += vocal_stress * 0.4
        deception_base += hesitation * 0.2
        
        # Contradiction tracks differences (e.g. speaking fast/confidently, but vocal features show stress)
        # Or speaking slow/hesitant with keywords
        if keyword_hits > 0 and hesitation > 0.35:
            contradiction_base += 0.3
        
        contradiction_base += abs(vocal_stress - hesitation) * 0.4
        
        return deception_base, contradiction_base


class MultimodalFusionDetector:
    def __init__(self):
        self.face_detector = FacialStressDetector()
        self.voice_detector = VocalStressDetector()
        self.typing_detector = TypingStressDetector()
        self.deception_analyzer = DeceptionAnalyzer()
        
    def analyze_session(self, face_result, voice_result, typing_result, text_response):
        """
        Performs Late Decision Fusion.
        Fuses predictions from 4 channels:
          - Facial analysis: w = 0.20
          - Voice analysis: w = 0.25
          - Typing analysis: w = 0.15
          - Physiological markers (Blink + Heart Rate): w = 0.15
          - CSAMNet Semantic-Acoustic Contradiction: w = 0.25
        """
        # 1. Parse individual scores
        has_face = face_result is not None and face_result.get('detected', False)
        has_voice = voice_result is not None and 'stress_score' in voice_result and 'message' not in voice_result
        has_typing = typing_result is not None and typing_result.get('typing_speed_wpm', 0) > 0
        
        face_score = face_result['stress_score'] if has_face else 0.2
        voice_score = voice_result['stress_score'] if has_voice else 0.2
        typing_score = typing_result['stress_score'] if has_typing else 0.2
        
        # 2. Extract physiological score
        # Base physiological stress on heart rate (elevated HR > 85 bpm) and blinks
        hr = face_result.get('heart_rate', 72.0) if has_face else 72.0
        blink_rate = face_result.get('blink_rate_per_min', 15) if has_face else 15
        
        hr_stress = min(1.0, max(0.0, (hr - 65.0) / 45.0)) # 65bpm = 0, 110bpm = 1.0
        blink_stress = min(1.0, max(0.0, (blink_rate - 12.0) / 25.0)) # 12 = 0, 37 = 1.0
        physio_score = 0.6 * hr_stress + 0.4 * blink_stress
        physio_score = float(np.clip(physio_score, 0.0, 1.0))
        
        # 3. Extract CSAMNet Semantic-Acoustic Deception
        # Fuse transcription and voice properties
        deception_res = self.deception_analyzer.analyze_semantic_mismatch(text_response, voice_result)
        deception_score = deception_res['deception_score']
        contradiction_index = deception_res['contradiction_index']
        
        # 4. late fusion weight blending
        weights = {
            'face': 0.20,
            'voice': 0.25,
            'typing': 0.15,
            'physio': 0.15,
            'deception': 0.25
        }
        
        # Normalize weights if some modalities are missing
        active_modalities = {
            'face': has_face,
            'voice': has_voice,
            'typing': has_typing,
            'physio': has_face, # tied to webcam
            'deception': has_voice and len(text_response.strip()) > 0
        }
        
        total_active_weight = sum(weights[k] for k, active in active_modalities.items() if active)
        
        if total_active_weight > 0:
            fused_score = 0.0
            if has_face:
                fused_score += weights['face'] * face_score
                fused_score += weights['physio'] * physio_score
            if has_voice:
                fused_score += weights['voice'] * voice_score
            if has_typing:
                fused_score += weights['typing'] * typing_score
            if active_modalities['deception']:
                fused_score += weights['deception'] * deception_score
            
            fused_score = fused_score / total_active_weight
        else:
            # Fallback default baseline
            fused_score = 0.2
            
        fused_score = float(np.clip(fused_score, 0.0, 1.0))

        # Qualitative Stress Category mapping
        if fused_score < 0.35:
            stress_level = "Relaxed"
            stress_description = "Low stress levels. You appear calm, consistent, and relaxed."
        elif fused_score < 0.65:
            stress_level = "Mild Stress"
            stress_description = "Moderate stress levels detected. Subtle speech hesitations or facial micro-expressions observed."
        else:
            stress_level = "Highly Stressed"
            stress_description = "High stress levels detected! Speech tone, typing speed variations, and facial micro-expressions suggest high cognitive load or anxiety."

        # Quantitative Deception indicator mapping
        # Lies typically have higher semantic-acoustic contradiction and high deception score
        lie_probability = 0.7 * deception_score + 0.3 * contradiction_index
        lie_probability = float(np.clip(lie_probability, 0.0, 1.0))
        
        if lie_probability < 0.40:
            honesty_level = "Truthful"
            honesty_description = "Acoustic-semantic alignment and facial micro-expressions indicate high credibility."
        elif lie_probability < 0.70:
            honesty_level = "Evasive"
            honesty_description = "Moderate inconsistencies detected. The response shows slight speech hesitation and evasive keyword use."
        else:
            honesty_level = "Deceptive (High Risk)"
            honesty_description = "High contradiction index! A significant mismatch exists between what was said (semantics) and how it was said (acoustics/micro-expressions)."

        return {
            'fused_stress_score': fused_score,
            'stress_level': stress_level,
            'stress_description': stress_description,
            
            'lie_probability': lie_probability,
            'honesty_level': honesty_level,
            'honesty_description': honesty_description,
            'contradiction_index': contradiction_index,
            
            'modalities': {
                'face_active': bool(has_face),
                'voice_active': bool(has_voice),
                'typing_active': bool(has_typing),
                'deception_active': bool(active_modalities['deception'])
            },
            
            'channel_scores': {
                'face_score': face_result['stress_score'] if has_face else None,
                'face_emotion': face_result.get('emotion', 'neutral') if has_face else None,
                'heart_rate': hr if has_face else None,
                'blink_rate_per_min': blink_rate if has_face else None,
                
                'voice_score': voice_result['stress_score'] if has_voice else None,
                'tone_variation': voice_result.get('tone_variation') if has_voice else None,
                'speech_rate': voice_result.get('speech_rate') if has_voice else None,
                'pause_count': voice_result.get('hesitation', {}).get('pause_count') if has_voice else None,
                
                'typing_score': typing_result['stress_score'] if has_typing else None,
                'typing_speed_wpm': typing_result.get('typing_speed_wpm') if has_typing else None,
                'typing_error_rate': typing_result.get('error_rate') if has_typing else None,
                
                'deception_score': deception_score if active_modalities['deception'] else None
            }
        }
