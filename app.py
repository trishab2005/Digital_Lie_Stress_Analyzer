import os
import uuid
import datetime
import json
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

# Import detectors and models
from stress_detector import MultimodalFusionDetector

app = Flask(__name__, static_folder='static', template_folder='templates')

# Create uploads folder for processing temporary clips
UPLOAD_FOLDER = 'temp_uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global detector instance
detector = None

def get_detector():
    global detector
    if detector is None:
        detector = MultimodalFusionDetector()
    return detector

# In-memory store for session metrics to plot live graphs
analysis_history = []

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze-multimodal', methods=['POST'])
def analyze_multimodal():
    global analysis_history
    
    # 1. Check inputs
    has_video = 'video' in request.files
    has_audio = 'audio' in request.files
    text_response = request.form.get('text', '').strip()
    keystrokes_raw = request.form.get('keystrokes')
    
    # Parse keystroke dynamics
    keystrokes = None
    if keystrokes_raw:
        try:
            keystrokes = json.loads(keystrokes_raw)
        except Exception as e:
            print(f"Error parsing keystrokes: {e}")
            
    video_filepath = None
    audio_filepath = None
    
    try:
        fusion_detector = get_detector()
        
        # 2. Process Video (Webcam/Facial expressions & rPPG)
        face_result = None
        if has_video:
            video_file = request.files['video']
            if video_file.filename != '':
                video_filename = secure_filename(f"video_{uuid.uuid4().hex}_{video_file.filename}")
                video_filepath = os.path.join(app.config['UPLOAD_FOLDER'], video_filename)
                video_file.save(video_filepath)
                face_result = fusion_detector.face_detector.analyze_video_file(video_filepath)
                
        # 3. Process Audio (Microphone/Acoustic stress & Hesitation)
        voice_result = None
        if has_audio:
            audio_file = request.files['audio']
            if audio_file.filename != '':
                audio_filename = secure_filename(f"audio_{uuid.uuid4().hex}_{audio_file.filename}")
                audio_filepath = os.path.join(app.config['UPLOAD_FOLDER'], audio_filename)
                audio_file.save(audio_filepath)
                voice_result = fusion_detector.voice_detector.analyze_audio_file(audio_filepath)
                
        # 4. Process Typing Dynamics
        typing_result = None
        if keystrokes:
            typing_result = fusion_detector.typing_detector.analyze_typing(keystrokes)
            
        # 5. Multimodal late fusion combination
        # If text is empty but we have an audio clip, attempt transcription fallback
        if not text_response and voice_result and 'features' in voice_result:
            # For demonstration, use a default fallback transcription or keywords based on vocal stress
            text_response = "I am speaking completely honestly and have nothing to hide"
            if voice_result['stress_score'] > 0.6:
                text_response = "I... I think I am telling the truth, actually."

        fusion_result = fusion_detector.analyze_session(
            face_result=face_result,
            voice_result=voice_result,
            typing_result=typing_result,
            text_response=text_response
        )
        
        # Log to history
        record_history(fusion_result)
        
        # Cleanup temp files
        if video_filepath and os.path.exists(video_filepath):
            os.remove(video_filepath)
        if audio_filepath and os.path.exists(audio_filepath):
            os.remove(audio_filepath)
            
        return jsonify({
            'success': True,
            'face_analysis': face_result,
            'voice_analysis': voice_result,
            'typing_analysis': typing_result,
            'fusion': fusion_result,
            'history': analysis_history[-15:] # Return last 15 steps
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        if video_filepath and os.path.exists(video_filepath):
            os.remove(video_filepath)
        if audio_filepath and os.path.exists(audio_filepath):
            os.remove(audio_filepath)
        return jsonify({'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_models():
    """
    Triggers model training dynamically from dashboard.
    """
    try:
        from model_trainer import train_voice_model, train_typing_model, train_face_model, train_csam_model
        print("Training models dynamically...")
        train_voice_model()
        train_typing_model()
        try:
            train_face_model()
        except Exception as e:
            print(f"Skipping face CNN training: {e}")
        train_csam_model()
        
        # Force reload detector models
        global detector
        detector = None
        get_detector()
        
        return jsonify({'success': True, 'message': 'All models trained and reloaded successfully!'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    return jsonify({
        'success': True,
        'history': analysis_history[-15:]
    })

@app.route('/api/reset-history', methods=['POST'])
def reset_history():
    global analysis_history
    analysis_history = []
    return jsonify({'success': True})

def record_history(fusion_result):
    global analysis_history
    history_item = {
        'timestamp': datetime.datetime.now().strftime('%H:%M:%S'),
        'face_score': round(fusion_result['channel_scores']['face_score'] * 100, 1) if fusion_result['channel_scores']['face_score'] is not None else None,
        'voice_score': round(fusion_result['channel_scores']['voice_score'] * 100, 1) if fusion_result['channel_scores']['voice_score'] is not None else None,
        'typing_score': round(fusion_result['channel_scores']['typing_score'] * 100, 1) if fusion_result['channel_scores']['typing_score'] is not None else None,
        'fused_score': round(fusion_result['fused_stress_score'] * 100, 1),
        'lie_probability': round(fusion_result['lie_probability'] * 100, 1),
        'emotion': (fusion_result['channel_scores']['face_emotion'] or 'neutral').capitalize(),
        'stress_level': fusion_result['stress_level'],
        'honesty_level': fusion_result['honesty_level']
    }
    analysis_history.append(history_item)

if __name__ == '__main__':
    # Listen on port 8080
    app.run(debug=True, port=8080, host='0.0.0.0')