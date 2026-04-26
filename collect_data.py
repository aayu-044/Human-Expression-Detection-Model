import cv2
import mediapipe as mp
import csv
import os

# 1. Setup MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# 2. Prepare the CSV File
csv_file = 'gesture_dataset.csv'

# If the file doesn't exist, create it and write the header row
if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        # Header: label, then x0, y0, z0, x1, y1, z1... up to 20
        header = ['label']
        for i in range(21):
            header.extend([f'x{i}', f'y{i}', f'z{i}'])
        writer.writerow(header)

cap = cv2.VideoCapture(0)
print("-----------------------------------------")
print("DATA COLLECTION STARTED!")
print("Press '0' to record THUMBS UP")
print("Press '1' to record OPEN PALM")
print("Press '2' to record PEACE SIGN")
print("Press 'q' to QUIT")
print("-----------------------------------------")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    # Listen for a key press
    key = cv2.waitKey(1) & 0xFF

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract the 63 coordinates (21 points * x,y,z)
            row = []
            for landmark in hand_landmarks.landmark:
                row.extend([landmark.x, landmark.y, landmark.z])

            # Save the data based on which key you press
            if key == ord('0'):
                with open(csv_file, mode='a', newline='') as f:
                    csv.writer(f).writerow(['Thumbs Up'] + row)
                print("Saved: Thumbs Up")
            elif key == ord('1'):
                with open(csv_file, mode='a', newline='') as f:
                    csv.writer(f).writerow(['Open Palm'] + row)
                print("Saved: Open Palm")
            elif key == ord('2'):
                with open(csv_file, mode='a', newline='') as f:
                    csv.writer(f).writerow(['Peace Sign'] + row)
                print("Saved: Peace Sign")

    cv2.imshow('Data Collection', frame)
    
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()