import cv2
import mediapipe as mp
from mediapipe.tasks import python
import numpy as np
import os
import absl.logging

absl.logging.set_verbosity(absl.logging.ERROR)

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=base_options, 
    num_hands=1, 
    min_hand_detection_confidence=0.6
)
detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

mp_drawing = mp.tasks.vision.drawing_utils
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing_styles = mp.tasks.vision.drawing_styles

cv2.namedWindow("Meme Display", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Meme Display", 500, 500)
current_meme = None

def draw_landmarks_and_detect(img, detection_results):
    img_copy = np.copy(img)

    if detection_results.hand_landmarks:
        for hand_landmarks in detection_results.hand_landmarks:
            mp_drawing.draw_landmarks(
                img_copy,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            
            gesture = None
            
            
            index_up = hand_landmarks[8].y < hand_landmarks[6].y
            middle_up = hand_landmarks[12].y < hand_landmarks[10].y
            ring_up = hand_landmarks[16].y < hand_landmarks[14].y
            pinky_up = hand_landmarks[20].y < hand_landmarks[18].y
            thumb_up = hand_landmarks[4].x < hand_landmarks[3].x

            if thumb_up and not index_up and not middle_up:
                gesture = "like.jpg"
            
            # Указательный и средний
            elif not thumb_up and index_up and middle_up and not ring_up:
                gesture = "peace.jpg"
                
            # Открытая ладонь
            elif index_up and middle_up and ring_up and pinky_up:
                gesture = "wtf.jpg"
            
            if gesture:
                cv2.putText(img_copy, f"Gesture: {gesture}", (10, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                global current_meme
                if current_meme != gesture:
                    current_meme = gesture
                    meme_path = os.path.join("memes", current_meme)
                    
                    if os.path.exists(meme_path):
                        meme_img = cv2.imread(meme_path)
                        meme_img = cv2.resize(meme_img, (500, 500))
                        cv2.imshow("Meme Display", meme_img)
                    else:
                        print(f"Внимание: Нет файла {meme_path} в папке memes!")

    return img_copy

def process_frame(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    detection_result = detector.detect(mp_image)
    
    drawn_image = draw_landmarks_and_detect(mp_image.numpy_view(), detection_result)

    return cv2.cvtColor(drawn_image, cv2.COLOR_RGB2BGR)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()

    if ret:
        frame = cv2.flip(frame, 1)
        
        img = process_frame(frame)
        cv2.imshow("Camera", img)

        key = cv2.waitKey(1)
        if key == 27:
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()