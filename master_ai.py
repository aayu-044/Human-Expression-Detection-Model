import cv2
import mediapipe as mp
import pickle
from deepface import DeepFace

# --- 1. SETUP THE BRAINS ---
print("Loading Gesture Model...")
with open('gesture_model.pkl', 'rb') as f:
    gesture_model = pickle.load(f)

# The Fusion Logic Function: Gesture = Baseline Meaning, Emotion = Tone
def interpret_meaning(emotion, gesture):
    e = emotion.lower()
    g = gesture.lower()

    # --- BASELINE 1: THUMBS UP ("Thank you") ---
    if g == 'thumbs up':
        if e == 'happy': return '"Thank you so much! You made my day!"'
        elif e == 'neutral': return '"Thanks."'
        elif e == 'angry': return '"Oh, thanks a lot. (Sarcastic)"'

    # --- BASELINE 2: OPEN PALM ("Greetings") ---
    elif g == 'open palm':
        if e == 'happy': return '"Hey there! So great to see you!"'
        elif e == 'neutral': return '"Hello."'
        elif e == 'angry': return '"Oh... it is you. What do you want?"'

    # --- BASELINE 3: PEACE SIGN ("I am fine") ---
    elif g == 'peace sign':
        if e == 'happy': return '"I am doing absolutely great!"'
        elif e == 'neutral': return '"I am fine, just chilling."'
        elif e == 'angry': return '"I said I am FINE. Leave me alone."'

    # Safety net for missing combinations
    return f"[{e.capitalize()} Face + {g.title()}]"

# --- 2. SETUP COMPUTER VISION ---
# Hand Tracking initialization
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)

# Variables to hold the current states
current_gesture = "None"
current_emotion = "neutral"
meaning = "Waiting for input..."

# Frame counter to keep video smooth
frame_count = 0

print("Webcam Active! Press 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # Mirror the frame for a natural viewing experience
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    frame_count += 1

    # --- BRANCH A: FACIAL EMOTION (Runs every 10 frames to save CPU) ---
    if frame_count % 10 == 0:
        try:
            # Using the fast MediaPipe backend for face detection
            face_result = DeepFace.analyze(
                img_path = rgb_frame, 
                actions = ['emotion'], 
                enforce_detection = False, 
                detector_backend = 'mediapipe',
                silent = True
            )
            
            if face_result and len(face_result) > 0:
                raw_emotion = face_result[0]['dominant_emotion']
                
                # The 3-Emotion Filter: Only allow our core emotions through
                if raw_emotion in ['happy', 'angry', 'neutral']:
                    current_emotion = raw_emotion
                else:
                    # Ignore sad, fear, surprise, disgust -> default to neutral
                    current_emotion = 'neutral'
            else:
                current_emotion = "No Face Found"
        except Exception as e:
            current_emotion = "No Face Found"

    # --- BRANCH B: HAND GESTURE (Runs every frame) ---
    results = hands.process(rgb_frame)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the skeletal mesh on your hand
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract the 63 coordinates
            row = []
            for landmark in hand_landmarks.landmark:
                row.extend([landmark.x, landmark.y, landmark.z])

            # Predict gesture instantly
            current_gesture = gesture_model.predict([row])[0]
    else:
        current_gesture = "None"

    # --- FUSION LAYER ---
    if current_gesture != "None" and current_emotion != "No Face Found":
        meaning = interpret_meaning(current_emotion, current_gesture)
    else:
        meaning = "Waiting for both face and hand..."

    # --- DISPLAY UI ---
    # Draw a dark background box for the text to make it readable
    cv2.rectangle(frame, (0, 0), (640, 80), (0, 0, 0), -1)
    
    # Print the raw visual detections
    cv2.putText(frame, f"Face: {current_emotion.capitalize()} | Hand: {current_gesture}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Print the Final Translated Meaning
    cv2.putText(frame, f"Translation: {meaning}", 
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Multimodal Subtitle AI', frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()