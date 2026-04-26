import cv2
import mediapipe as mp
import pickle
import numpy as np

print("1. Loading AI Model...")
# Load the trained brain
with open('gesture_model.pkl', 'rb') as f:
    model = pickle.load(f)

print("2. Starting MediaPipe...")
# Initialize the skeletal tracker
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

print("3. Firing up Webcam! Press 'q' to quit.")
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: 
        break

    # Mirror the frame
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the skeletal mesh on your hand
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract the exactly 63 coordinates just like we did in data collection
            row = []
            for landmark in hand_landmarks.landmark:
                row.extend([landmark.x, landmark.y, landmark.z])

            # The AI expects a 2D array, so we wrap 'row' in an extra set of brackets
            # It instantly predicts which of your 3 gestures this matches
            prediction = model.predict([row])[0]

            # Draw a black box behind the text for readability
            cv2.rectangle(frame, (5, 10), (350, 70), (0, 0, 0), -1)
            
            # Print the winning prediction on the screen!
            cv2.putText(frame, f"AI Sees: {prediction}", 
                        (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow('Phase 3: Live Gesture AI', frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
