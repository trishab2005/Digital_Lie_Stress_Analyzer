import os
import numpy as np
import pickle
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import random

# Ensure models directory exists
os.makedirs('models', exist_ok=True)

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)
torch.manual_seed(42)

# ==========================================
# 1. TRAIN AUDIO/VOICE STRESS CLASSIFIER
# ==========================================
def train_voice_model():
    print("Generating synthetic audio features for voice stress model...")
    n_samples = 500
    n_features = 40  # mean (20) & std (20) of 20 MFCCs
    
    # Class 0: Relaxed, Class 1: Stressed
    # Stressed speech features higher energy, variance and shifts.
    X_relaxed = np.random.normal(loc=0.0, scale=1.0, size=(n_samples // 2, n_features))
    X_stressed = np.random.normal(loc=1.1, scale=1.3, size=(n_samples // 2, n_features))
    
    X = np.vstack([X_relaxed, X_stressed])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    
    # Shuffle
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    X, y = X[indices], y[indices]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_scaled, y_train)
    
    accuracy = clf.score(X_test_scaled, y_test)
    print(f"Voice Stress Classifier trained. Test Accuracy: {accuracy * 100:.2f}%")
    
    # Save model and scaler
    with open('models/voice_classifier.pkl', 'wb') as f:
        pickle.dump({'model': clf, 'scaler': scaler}, f)
    print("Saved voice model to models/voice_classifier.pkl")

# ==========================================
# 2. TRAIN TYPING STRESS CLASSIFIER
# ==========================================
def train_typing_model():
    print("Generating synthetic keystroke features for typing stress model...")
    n_samples = 400
    # Features: avg_hold, std_hold, avg_flight, std_flight, wpm, error_rate, hesitations
    n_features = 7
    
    # Class 0: Relaxed, Class 1: Stressed
    # Stressed typing: higher hold times (tension), higher flight time variance, lower/higher WPM, higher error rate, more hesitations
    X_relaxed = np.random.normal(loc=[100.0, 15.0, 180.0, 30.0, 50.0, 0.03, 0.2], 
                                  scale=[15.0, 4.0, 25.0, 8.0, 8.0, 0.01, 0.4], 
                                  size=(n_samples // 2, n_features))
    X_stressed = np.random.normal(loc=[145.0, 35.0, 260.0, 95.0, 32.0, 0.15, 2.5], 
                                   scale=[30.0, 12.0, 75.0, 35.0, 12.0, 0.06, 1.2], 
                                   size=(n_samples // 2, n_features))
    
    # Clean bounds
    X_relaxed[:, 5] = np.clip(X_relaxed[:, 5], 0.0, 1.0)
    X_relaxed[:, 6] = np.clip(X_relaxed[:, 6], 0.0, 10.0)
    X_stressed[:, 5] = np.clip(X_stressed[:, 5], 0.0, 1.0)
    X_stressed[:, 6] = np.clip(X_stressed[:, 6], 0.0, 15.0)

    X = np.vstack([X_relaxed, X_stressed])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    
    # Shuffle
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    X, y = X[indices], y[indices]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_scaled, y_train)
    
    accuracy = clf.score(X_test_scaled, y_test)
    print(f"Typing Stress Classifier trained. Test Accuracy: {accuracy * 100:.2f}%")
    
    # Save model and scaler
    with open('models/typing_classifier.pkl', 'wb') as f:
        pickle.dump({'model': clf, 'scaler': scaler}, f)
    print("Saved typing model to models/typing_classifier.pkl")

# ==========================================
# 3. TRAIN FACIAL EXPRESSION CNN
# ==========================================
def train_face_model():
    print("Generating synthetic face images for Keras CNN emotion classifier...")
    # Classes: 0: Anger, 1: Fear, 2: Happy, 3: Sad, 4: Neutral
    classes = ['anger', 'fear', 'happy', 'sad', 'neutral']
    num_classes = len(classes)
    img_size = 48
    samples_per_class = 200
    
    X = []
    y = []
    
    # Generate facial drawing structures with noise to train the CNN
    for class_idx, label in enumerate(classes):
        for _ in range(samples_per_class):
            img = np.zeros((img_size, img_size), dtype=np.uint8) + 128  # mid-gray background
            
            # Draw eyes
            img[15:18, 12:15] = 30 # Left eye
            img[15:18, 32:35] = 30 # Right eye
            
            # Draw expressions
            if label == 'happy':
                img[32:34, 18:30] = 30
                img[30:32, 16:18] = 30
                img[30:32, 30:32] = 30
            elif label == 'sad':
                img[30:32, 18:30] = 30
                img[32:34, 16:18] = 30
                img[32:34, 30:32] = 30
            elif label == 'anger':
                # Angry slanting eyebrows
                img[12, 10:16] = 30
                img[13, 13:16] = 30
                img[12, 32:38] = 30
                img[13, 32:35] = 30
                # Tight straight mouth
                img[31:33, 18:30] = 30
            elif label == 'fear':
                # Raised eyebrows
                img[10:12, 11:15] = 30
                img[10:12, 33:37] = 30
                # Open mouth gasp
                img[30:34, 21:27] = 30
            elif label == 'neutral':
                img[31:32, 18:30] = 30
                
            # Add Gaussian noise to create variation
            noise = np.random.normal(0, 15, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            X.append(img)
            y.append(class_idx)
            
    X = np.array(X, dtype=np.float32) / 255.0
    X = X.reshape(-1, img_size, img_size, 1)
    y = np.array(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
    
    # Define ConvNet
    model = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=(img_size, img_size, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
                  
    print("Training Face CNN model...")
    model.fit(X_train, y_train, epochs=8, batch_size=32, validation_data=(X_test, y_test), verbose=1)
    
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Face CNN trained. Test Accuracy: {acc * 100:.2f}%")
    
    # Save the modern Keras model format
    model.save('models/face_cnn.keras')
    print("Saved face CNN model to models/face_cnn.keras")

# ==========================================
# 4. TRAIN PYTORCH CSAM-NET FUSION MODEL
# ==========================================
def train_csam_model():
    from models import CSAMNet, CSAMLoss, GradientSurgeryOptimizer
    from torch.utils.data import Dataset, DataLoader
    
    print("Training PyTorch CSAM-Net fusion model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Simulated dataset generator
    class DeceptionDataset(Dataset):
        def __init__(self, num_samples=300, text_len=32, audio_len=120, feat_dim=768):
            self.num_samples = num_samples
            self.text_len = text_len
            self.audio_len = audio_len
            self.feat_dim = feat_dim

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            label = torch.randint(0, 2, (1,)).squeeze()
            text_emb = torch.randn(self.text_len, self.feat_dim)
            audio_emb = torch.randn(self.audio_len, self.feat_dim)
            
            # Inject correlations
            if label == 1:
                audio_emb += 2.2  # Acoustic stress shift
                text_emb -= 1.2   # Semantic mismatch
                
            mask = torch.ones(self.text_len)
            return text_emb, audio_emb, mask, label

    train_dataset = DeceptionDataset(num_samples=300)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    model = CSAMNet(input_dim=768, hidden_dim=512, num_heads=8).to(device)
    criterion = CSAMLoss().to(device)
    
    base_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    pcgrad_optimizer = GradientSurgeryOptimizer(base_optimizer, model.parameters())
    
    epochs = 10
    model.train()
    
    for epoch in range(epochs):
        epoch_bce_loss = 0.0
        epoch_cont_loss = 0.0
        correct = 0
        total = 0
        
        for text_emb, audio_emb, mask, labels in train_loader:
            text_emb, audio_emb = text_emb.to(device), audio_emb.to(device)
            mask, labels = mask.to(device), labels.to(device)
            
            pcgrad_optimizer.zero_grad()
            
            logits, pooled_txt, pooled_sph, _ = model(text_emb, audio_emb, mask)
            
            bce_loss, contrastive_loss = criterion(logits, labels, pooled_txt, pooled_sph)
            losses = [bce_loss, contrastive_loss]
            
            pcgrad_optimizer.pc_backward(losses)
            pcgrad_optimizer.step()
            
            epoch_bce_loss += bce_loss.item()
            epoch_cont_loss += contrastive_loss.item()
            
            preds = (torch.sigmoid(logits).view(-1) >= 0.5).int()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
        avg_bce = epoch_bce_loss / len(train_loader)
        avg_cont = epoch_cont_loss / len(train_loader)
        accuracy = (correct / total) * 100
        print(f"CSAM-Net Epoch [{epoch+1}/{epochs}] | BCE: {avg_bce:.4f} | Contrastive: {avg_cont:.4f} | Acc: {accuracy:.2f}%")
        
    torch.save(model.state_dict(), 'models/csam_net.pth')
    print("Saved CSAM-Net PyTorch model to models/csam_net.pth")

if __name__ == '__main__':
    train_voice_model()
    train_typing_model()
    # Note: Keras CNN requires tensorflow, which will be verified once virtual environment is fully built.
    try:
        train_face_model()
    except Exception as e:
        print(f"Skipping face model train in local run (needs tensorflow): {e}")
    train_csam_model()
