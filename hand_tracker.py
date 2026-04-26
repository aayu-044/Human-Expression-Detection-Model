import cv2
import mediapipe as mp

# 1. Initialize MediaPipe Hands utility classes
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# 2. Configure the Hands model
# We set max_num_hands=1 to keep it simple for now. 
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# 3. Start Video Capture (0 is usually the default laptop webcam)
cap = cv2.VideoCapture(0)

print("Webcam started! Show your hand to the camera. Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame.")
        break

    # Flip the frame horizontally for a natural mirror-like view
    frame = cv2.flip(frame, 1)

    # MediaPipe expects RGB images, but OpenCV reads in BGR format
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 4. Process the image to find hand landmarks
    results = hands.process(frame_rgb)

    # 5. Draw the landmarks if a hand is detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # This draws the red dots and white lines on your hand
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS
            )

    # 6. Display the frame
    cv2.imshow('Phase 1: Hand Tracking', frame)

    # Press 'q' to break the loop and close the window
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up resources
cap.release()
cv2.destroyAllWindows()