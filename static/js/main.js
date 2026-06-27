// Keystroke Dynamics & Media State variables
let activeQuestionIndex = -1;
const interviewQuestions = [
    "State your name, position, and explain your key responsibilities.",
    "Have you ever shared confidential company files or source code without authorization?",
    "Have you ever attempted to bypass cybersecurity authentication systems in your previous role?",
    "Are you answering these questions completely truthfully and without any coaching?",
    "Explain any discrepancies or unexplained gaps in your resume."
];

let camStream = null;
let micStream = null;
let videoRecorder = null;
let audioRecorder = null;
let videoChunks = [];
let audioChunks = [];
let isRecording = false;

// Keystroke dynamics trackers
let keystrokeData = {
    hold_times: [],
    flight_times: [],
    backspace_count: 0,
    typing_duration: 0,
    text_length: 0
};
let lastKeyPressTime = null;
let holdStartTimes = {};
let typingStart = null;

// UI Chart
let timelineChart = null;

// Initialize on DOM load
document.addEventListener('DOMContentLoaded', () => {
    initChart();
    loadHistory();

    // Event bindings
    document.getElementById('btn-camera').addEventListener('click', toggleCamera);
    document.getElementById('btn-mic').addEventListener('click', toggleMic);
    document.getElementById('btn-next-question').addEventListener('click', handleNextQuestion);
    document.getElementById('btn-breathing').addEventListener('click', toggleBreathingGuide);
    document.getElementById('btn-train-models').addEventListener('click', trainModels);

    // Keystroke tracking bindings
    const textArea = document.getElementById('response-text');
    textArea.addEventListener('keydown', handleKeyDown);
    textArea.addEventListener('keyup', handleKeyUp);
});

// Camera activation
async function toggleCamera() {
    const video = document.getElementById('webcam');
    const overlay = document.getElementById('camera-overlay');
    const camBtn = document.getElementById('btn-camera');
    const micBtn = document.getElementById('btn-mic');
    
    if (camStream) {
        // Stop Camera
        camStream.getTracks().forEach(track => track.stop());
        camStream = null;
        video.srcObject = null;
        video.classList.add('placeholder-bg');
        overlay.classList.remove('hidden');
        document.getElementById('scanning-line').classList.add('hidden');
        camBtn.innerHTML = '<i class="fa-solid fa-video"></i> Start Camera';
        micBtn.disabled = true;
        document.getElementById('btn-next-question').disabled = true;
    } else {
        try {
            camStream = await navigator.mediaDevices.getUserMedia({ 
                video: { width: 640, height: 480 }, 
                audio: false 
            });
            video.srcObject = camStream;
            video.classList.remove('placeholder-bg');
            overlay.classList.add('hidden');
            document.getElementById('scanning-line').classList.remove('hidden');
            camBtn.innerHTML = '<i class="fa-solid fa-video-slash"></i> Stop Camera';
            micBtn.disabled = false;
            updateTerminalMsg("Webcam active. Please click 'Start Mic' to set up audio parameters.");
        } catch (err) {
            console.error('Camera access error:', err);
            updateTerminalMsg("Error: Camera access denied. Please allow camera permissions.");
        }
    }
}

// Mic activation
async function toggleMic() {
    const micBtn = document.getElementById('btn-mic');
    const micText = document.getElementById('mic-text');
    const micWave = document.getElementById('mic-wave');
    const nextBtn = document.getElementById('btn-next-question');
    
    if (micStream) {
        micStream.getTracks().forEach(track => track.stop());
        micStream = null;
        micBtn.innerHTML = '<i class="fa-solid fa-microphone"></i> Start Mic';
        micText.innerHTML = '<i class="fa-solid fa-microphone-slash"></i> Mic Off';
        micWave.classList.remove('active');
        nextBtn.disabled = true;
    } else {
        try {
            micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            micBtn.innerHTML = '<i class="fa-solid fa-microphone-lines-slash"></i> Stop Mic';
            micText.innerHTML = '<i class="fa-solid fa-microphone"></i> Microphone Active';
            micWave.classList.add('active');
            nextBtn.disabled = false;
            updateTerminalMsg("System initialized. Click 'Begin Interview' to start the interrogation protocol.");
        } catch (err) {
            console.error('Microphone access error:', err);
            updateTerminalMsg("Error: Microphone access denied. Please allow microphone permissions.");
        }
    }
}

// Interrogation question router
function handleNextQuestion() {
    const textArea = document.getElementById('response-text');
    const nextBtn = document.getElementById('btn-next-question');
    
    if (isRecording) {
        // We are currently in a question, click represents "Submit Answer"
        submitAnswer();
        return;
    }

    // Move to next question
    activeQuestionIndex++;
    if (activeQuestionIndex < interviewQuestions.length) {
        document.getElementById('interview-question').textContent = `Q${activeQuestionIndex + 1}: ${interviewQuestions[activeQuestionIndex]}`;
        textArea.value = "";
        textArea.disabled = false;
        textArea.focus();
        
        // Reset keystroke buffers
        resetKeystrokeData();
        
        // Start recording audio/video streams
        startRecording();
        
        isRecording = true;
        nextBtn.innerHTML = '<i class="fa-solid fa-circle-check"></i> Submit Answer';
        nextBtn.className = 'btn btn-primary';
    } else {
        // Interview complete
        document.getElementById('interview-question').textContent = "POLYGRAPH SESSION COMPLETE. Thank you. Please inspect the diagnostics above.";
        textArea.value = "";
        textArea.disabled = true;
        activeQuestionIndex = -1;
        nextBtn.innerHTML = '<i class="fa-solid fa-circle-play"></i> Restart Session';
        nextBtn.className = 'btn btn-primary';
    }
}

// Media Recorder actions
function startRecording() {
    if (!camStream || !micStream) return;
    
    videoChunks = [];
    audioChunks = [];
    
    try {
        videoRecorder = new MediaRecorder(camStream, { mimeType: 'video/webm' });
        audioRecorder = new MediaRecorder(micStream, { mimeType: 'audio/webm' });
        
        videoRecorder.ondataavailable = e => { if (e.data.size > 0) videoChunks.push(e.data); };
        audioRecorder.ondataavailable = e => { if (e.data.size > 0) audioChunks.push(e.data); };
        
        videoRecorder.start();
        audioRecorder.start();
        
        // Start timer update
        let seconds = 0;
        document.getElementById('mic-duration').textContent = '0.0s';
        
        window.recordTimer = setInterval(() => {
            seconds += 0.5;
            document.getElementById('mic-duration').textContent = `${seconds.toFixed(1)}s`;
        }, 500);
        
        updateTerminalMsg("Recording visual patterns and voice acoustics... Speak clearly and type your response.");
    } catch (e) {
        console.error("Failed to start recording:", e);
    }
}

function submitAnswer() {
    const nextBtn = document.getElementById('btn-next-question');
    nextBtn.disabled = true;
    nextBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
    
    clearInterval(window.recordTimer);
    
    let stops = 0;
    const onRecorderStop = async () => {
        stops++;
        if (stops === 2) {
            // Both recorders have stopped, compile blobs
            const videoBlob = new Blob(videoChunks, { type: 'video/webm' });
            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            
            // Send to backend
            await sendMultimodalPayload(videoBlob, audioBlob);
            
            isRecording = false;
            nextBtn.disabled = false;
            nextBtn.innerHTML = '<i class="fa-solid fa-circle-play"></i> Next Question';
            document.getElementById('response-text').disabled = true;
        }
    };
    
    videoRecorder.onstop = onRecorderStop;
    audioRecorder.onstop = onRecorderStop;
    
    videoRecorder.stop();
    audioRecorder.stop();
}

// Keystroke Dynamics Logging
function resetKeystrokeData() {
    keystrokeData = {
        hold_times: [],
        flight_times: [],
        backspace_count: 0,
        typing_duration: 0,
        text_length: 0
    };
    lastKeyPressTime = null;
    holdStartTimes = {};
    typingStart = null;
    document.getElementById('typing-stats').textContent = "WPM: 0 | Backspaces: 0";
}

function handleKeyDown(e) {
    const timestamp = Date.now();
    
    if (typingStart === null) {
        typingStart = timestamp;
    }
    
    const key = e.key;
    if (key === 'Backspace' || key === 'Delete') {
        keystrokeData.backspace_count++;
    }
    
    // Store hold start time
    holdStartTimes[key] = timestamp;
    
    // Calculate flight time (time between last release/press and this press)
    if (lastKeyPressTime !== null) {
        const flightTime = timestamp - lastKeyPressTime;
        keystrokeData.flight_times.push(flightTime);
    }
    
    lastKeyPressTime = timestamp;
}

function handleKeyUp(e) {
    const timestamp = Date.now();
    const key = e.key;
    
    if (holdStartTimes[key]) {
        const holdTime = timestamp - holdStartTimes[key];
        keystrokeData.hold_times.push(holdTime);
        delete holdStartTimes[key];
    }
    
    // Dynamically estimate typing speed (WPM)
    if (typingStart !== null) {
        const durationSec = (timestamp - typingStart) / 1000.0;
        const text = e.target.value;
        const charCount = text.length;
        keystrokeData.text_length = charCount;
        keystrokeData.typing_duration = timestamp - typingStart;
        
        const words = charCount / 5.0;
        const minutes = durationSec / 60.0;
        const wpm = minutes > 0 ? Math.round(words / minutes) : 0;
        
        document.getElementById('typing-stats').textContent = `WPM: ${wpm} | Backspaces: ${keystrokeData.backspace_count}`;
    }
}

// POST Form payload
async function sendMultimodalPayload(videoBlob, audioBlob) {
    const textResponse = document.getElementById('response-text').value;
    
    const formData = new FormData();
    formData.append('video', videoBlob, 'recording.webm');
    formData.append('audio', audioBlob, 'recording.webm');
    formData.append('text', textResponse);
    formData.append('keystrokes', JSON.stringify(keystrokeData));
    
    try {
        const response = await fetch('/api/analyze-multimodal', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        if (data.success) {
            updateDashboard(data);
            updateTerminalMsg("Polygraph analysis updated. Signals logged.");
        } else {
            updateTerminalMsg(`Error during analysis: ${data.error}`);
        }
    } catch (e) {
        console.error(e);
        updateTerminalMsg("Error: Failed to connect to verification server.");
    }
}

// Update UI Gauge values
function updateDashboard(data) {
    const fusion = data.fusion;
    document.getElementById('diagnostic-time').textContent = `LOGGED: ${new Date().toLocaleTimeString()}`;
    
    // 1. Stress Gauge
    const stressPercent = Math.round(fusion.fused_stress_score * 100);
    document.getElementById('stress-percentage').textContent = `${stressPercent}%`;
    
    const stressLabel = document.getElementById('stress-label');
    stressLabel.textContent = fusion.stress_level;
    
    const stressGauge = document.getElementById('stress-gauge');
    const stressOffset = 251.2 - (251.2 * fusion.fused_stress_score);
    stressGauge.style.strokeDashoffset = stressOffset;
    
    let stressColor = 'var(--relaxed-color)';
    if (fusion.stress_level === 'Mild Stress') {
        stressColor = 'var(--mild-stress-color)';
    } else if (fusion.stress_level === 'Highly Stressed') {
        stressColor = 'var(--high-stress-color)';
        triggerAlertVisuals('stress-desc-box');
    }
    stressGauge.style.stroke = stressColor;
    stressLabel.style.color = stressColor;
    
    document.getElementById('stress-title').textContent = `${fusion.stress_level} Detected`;
    document.getElementById('stress-desc').textContent = fusion.stress_description;

    // 2. Deception Gauge
    const deceptionPercent = Math.round(fusion.lie_probability * 100);
    document.getElementById('deception-percentage').textContent = `${deceptionPercent}%`;
    
    const deceptionLabel = document.getElementById('deception-label');
    deceptionLabel.textContent = fusion.honesty_level;
    
    const deceptionGauge = document.getElementById('deception-gauge');
    const deceptionOffset = 251.2 - (251.2 * fusion.lie_probability);
    deceptionGauge.style.strokeDashoffset = deceptionOffset;
    
    let deceptionColor = 'var(--relaxed-color)';
    if (fusion.honesty_level === 'Evasive') {
        deceptionColor = 'var(--mild-stress-color)';
    } else if (fusion.honesty_level === 'Deceptive (High Risk)') {
        deceptionColor = 'var(--high-stress-color)';
        triggerAlertVisuals('deception-desc-box');
    }
    deceptionGauge.style.stroke = deceptionColor;
    deceptionLabel.style.color = deceptionColor;
    
    document.getElementById('deception-title').textContent = `${fusion.honesty_level} Protocol`;
    document.getElementById('deception-desc').textContent = `${fusion.honesty_description} (Contradiction Index: ${Math.round(fusion.contradiction_index * 100)}%)`;

    // 3. Update small breakdown cards
    const channels = fusion.channel_scores;
    
    // Face card
    if (channels.face_score !== null) {
        document.getElementById('cue-face-val').textContent = `${Math.round(channels.face_score * 100)}%`;
        document.getElementById('cue-face-bar').style.width = `${Math.round(channels.face_score * 100)}%`;
        document.getElementById('cue-face-emotion').textContent = `Emotion: ${channels.face_emotion.toUpperCase()}`;
        document.getElementById('cue-face-rppg').innerHTML = `<i class="fa-solid fa-heart-pulse"></i> ${channels.heart_rate} BPM`;
        document.getElementById('webcam-stats').textContent = `rPPG Heart Rate: ${channels.heart_rate} BPM | Blinks: ${channels.blink_rate_per_min || 15}/min`;
    }

    // Voice card
    if (channels.voice_score !== null) {
        document.getElementById('cue-voice-val').textContent = `${Math.round(channels.voice_score * 100)}%`;
        document.getElementById('cue-voice-bar').style.width = `${Math.round(channels.voice_score * 100)}%`;
        document.getElementById('cue-voice-hesitation').textContent = `Pauses: ${channels.pause_count}`;
        document.getElementById('cue-voice-pitch').textContent = `Speech: ${channels.speech_rate} syl/s`;
    }

    // Typing card
    if (channels.typing_score !== null) {
        document.getElementById('cue-typing-val').textContent = `${Math.round(channels.typing_score * 100)}%`;
        document.getElementById('cue-typing-bar').style.width = `${Math.round(channels.typing_score * 100)}%`;
        document.getElementById('cue-typing-wpm').textContent = `Speed: ${Math.round(channels.typing_speed_wpm)} WPM`;
        document.getElementById('cue-typing-errors').textContent = `Errors: ${channels.typing_error_rate}%`;
    }

    // 4. Update History Chart
    if (data.history) {
        updateChartData(data.history);
    }
}

// Flash background elements on warnings
function triggerAlertVisuals(elemId) {
    const box = document.getElementById(elemId);
    box.style.border = '1px solid rgba(239, 68, 68, 0.4)';
    box.style.background = 'rgba(239, 68, 68, 0.08)';
    setTimeout(() => {
        box.style.border = '1px solid var(--border-color)';
        box.style.background = 'rgba(0, 0, 0, 0.15)';
    }, 1500);
}

function updateTerminalMsg(text) {
    const inquisitorText = document.getElementById('interview-question');
    // If interview active, prefix system header
    if (activeQuestionIndex >= 0) {
        inquisitorText.innerHTML = `Q${activeQuestionIndex + 1}: ${interviewQuestions[activeQuestionIndex]}<br><span style="font-size:0.75rem;color:var(--primary-cyan);">${text}</span>`;
    } else {
        inquisitorText.textContent = text;
    }
}

// Chart timeline
function initChart() {
    const ctx = document.getElementById('timelineChart').getContext('2d');
    
    timelineChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Stress Index (%)',
                    borderColor: '#06b6d4',
                    borderWidth: 3,
                    pointBackgroundColor: '#ffffff',
                    pointBorderColor: '#06b6d4',
                    pointHoverRadius: 6,
                    tension: 0.35,
                    fill: true,
                    backgroundColor: 'rgba(6, 182, 212, 0.08)',
                    data: []
                },
                {
                    label: 'Deception Prob (%)',
                    borderColor: '#a855f7',
                    borderWidth: 3,
                    pointBackgroundColor: '#ffffff',
                    pointBorderColor: '#a855f7',
                    pointHoverRadius: 6,
                    tension: 0.35,
                    fill: true,
                    backgroundColor: 'rgba(168, 85, 247, 0.08)',
                    data: []
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#94a3b8',
                        font: { family: 'Outfit', size: 10 }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#94a3b8', font: { family: 'Outfit' } }
                },
                y: {
                    min: 0,
                    max: 100,
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#94a3b8', font: { family: 'Outfit' } }
                }
            }
        }
    });
}

function updateChartData(history) {
    if (!timelineChart) return;
    
    const labels = history.map(item => item.timestamp);
    const stressData = history.map(item => item.fused_score);
    const lieData = history.map(item => item.lie_probability);
    
    timelineChart.data.labels = labels;
    timelineChart.data.datasets[0].data = stressData;
    timelineChart.data.datasets[1].data = lieData;
    timelineChart.update();
}

async function loadHistory() {
    try {
        const response = await fetch('/api/history');
        const data = await response.json();
        if (data.success && data.history.length > 0) {
            updateChartData(data.history);
        }
    } catch (err) {
        console.warn('Failed to load metrics log history:', err);
    }
}

async function resetHistory() {
    try {
        await fetch('/api/reset-history', { method: 'POST' });
        if (timelineChart) {
            timelineChart.data.labels = [];
            timelineChart.data.datasets[0].data = [];
            timelineChart.data.datasets[1].data = [];
            timelineChart.update();
        }
        updateTerminalMsg("Historical session timeline metrics reset.");
    } catch (err) {
        console.error('History reset failed:', err);
    }
}

// Grounding Breathing Guide
let breathingActive = false;
let breathingInterval = null;

function toggleBreathingGuide() {
    const btn = document.getElementById('btn-breathing');
    const circle = document.getElementById('breath-circle');
    const instruction = document.getElementById('breath-instruction');
    
    if (breathingActive) {
        clearInterval(breathingInterval);
        breathingInterval = null;
        breathingActive = false;
        btn.textContent = 'Activate Breathing Guide';
        btn.className = 'btn btn-secondary btn-small w-100';
        circle.className = 'breathing-circle';
        instruction.textContent = 'Start Guide';
    } else {
        breathingActive = true;
        btn.textContent = 'Stop Breathing Guide';
        btn.className = 'btn btn-primary btn-small w-100';
        runBreathingSequence();
    }
}

function runBreathingSequence() {
    const circle = document.getElementById('breath-circle');
    const instruction = document.getElementById('breath-instruction');
    
    let step = 0; // Inhale, hold, exhale, hold
    
    const steps = [
        { class: 'inhale', text: 'Inhale...' },
        { class: 'hold', text: 'Hold...' },
        { class: 'exhale', text: 'Exhale...' },
        { class: 'hold', text: 'Hold...' }
    ];
    
    const cycle = () => {
        const current = steps[step];
        circle.className = `breathing-circle ${current.class}`;
        instruction.textContent = current.text;
        step = (step + 1) % 4;
    };
    
    cycle();
    breathingInterval = setInterval(cycle, 4000);
}

// Retrain Engine Models
async function trainModels() {
    const btn = document.getElementById('btn-train-models');
    const badge = document.getElementById('train-status');
    
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Training...';
    badge.textContent = "TRAINING...";
    badge.className = "badge badge-purple flashing-green";
    
    try {
        const response = await fetch('/api/train', { method: 'POST' });
        const data = await response.json();
        if (data.success) {
            badge.textContent = "MODELS ACTIVE";
            badge.className = "badge badge-purple";
            updateTerminalMsg("Training complete! All models reloaded successfully.");
        } else {
            badge.textContent = "TRAIN FAILED";
            badge.className = "badge badge-purple";
            updateTerminalMsg(`Error during model training: ${data.error}`);
        }
    } catch (err) {
        console.error(err);
        badge.textContent = "TRAIN FAILED";
        badge.className = "badge badge-purple";
        updateTerminalMsg("Connection error during retraining procedure.");
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-arrows-rotate"></i> Retrain Engine Models';
    }
}
