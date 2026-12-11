import cv2
import mediapipe as mp
from mediapipe.tasks import python
import numpy as np
import os
import absl.logging

absl.logging.set_verbosity(absl.logging.ERROR)

hand_base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
hand_options = mp.tasks.vision.HandLandmarkerOptions(base_options=hand_base_options, num_hands=1, min_hand_detection_confidence=0.6)
hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(hand_options)

face_base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
face_options = mp.tasks.vision.FaceLandmarkerOptions(base_options=face_base_options, num_faces=1, min_face_detection_confidence=0.5)
face_detector = mp.tasks.vision.FaceLandmarker.create_from_options(face_options)

mp_drawing = mp.tasks.vision.drawing_utils
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing_styles = mp.tasks.vision.drawing_styles

cv2.namedWindow("Meme Display", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Meme Display", 500, 500)
current_meme = None
current_mode = "HAND" 

def get_hand_gesture(hand_landmarks, face_landmarks=None):
    index_up = hand_landmarks[8].y < hand_landmarks[6].y
    middle_up = hand_landmarks[12].y < hand_landmarks[10].y
    ring_up = hand_landmarks[16].y < hand_landmarks[14].y
    pinky_up = hand_landmarks[20].y < hand_landmarks[18].y
    thumb_up = hand_landmarks[4].y < hand_landmarks[3].y

    if middle_up and not index_up and not ring_up and not pinky_up:
        return "wtf.jpg"

    if thumb_up and not index_up and not middle_up and not ring_up and not pinky_up: 
        return "like.jpg" 
    
    elif not thumb_up and not index_up and not middle_up and not ring_up and not pinky_up and hand_landmarks[4].y > hand_landmarks[3].y: 
        return "dislike.jpg"
    
    elif not thumb_up and index_up and middle_up and not ring_up and not pinky_up: 
        return "peace.jpg"
    
    elif index_up and not middle_up and not ring_up and not pinky_up and thumb_up: 
        return "pistolHead.jpg"
    
    elif not index_up and not middle_up and not ring_up and not pinky_up and not thumb_up:
        if face_landmarks:
            chin_y = face_landmarks[152].y
            hand_y = hand_landmarks[0].y
            face_center_x = face_landmarks[1].x
            if (chin_y - 0.25) < hand_y < chin_y and abs(hand_landmarks[0].x - face_center_x) < 0.3:
                return "yzhas.jpg"
        return None

    return None

def get_face_gesture(face_landmarks):
    top_lip_y = face_landmarks[13].y
    bottom_lip_y = face_landmarks[14].y
    mouth_open_dist = bottom_lip_y - top_lip_y

    left_eye_dist = face_landmarks[145].y - face_landmarks[159].y
    right_eye_dist = face_landmarks[374].y - face_landmarks[386].y

    if mouth_open_dist > 0.03: 
        return "tongue.png"
    elif left_eye_dist < 0.005 and right_eye_dist < 0.005:
        return "closeEye.jpg"

    return None

def process_frame(image):
    global current_mode, current_meme
    
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    img_copy = np.copy(image)
    
    gesture_to_show = None

    cv2.putText(img_copy, f"Mode: {current_mode} (1-Hand, 2-Face)", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if current_mode == "HAND":
        hand_result = hand_detector.detect(mp_image)
        
        face_result = face_detector.detect(mp_image)
        face_landmarks = face_result.face_landmarks[0] if face_result.face_landmarks else None

        if hand_result.hand_landmarks:
            hand_landmarks = hand_result.hand_landmarks[0]
            mp_drawing.draw_landmarks(img_copy, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())
            
            gesture = get_hand_gesture(hand_landmarks, face_landmarks)
            if gesture:
                gesture_to_show = gesture
                cv2.putText(img_copy, f"Hand: {gesture}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    elif current_mode == "FACE":
        face_result = face_detector.detect(mp_image)
        if face_result.face_landmarks:
            face_landmarks = face_result.face_landmarks[0]
            h, w, _ = image.shape
            x_min = int(min([lm.x for lm in face_landmarks]) * w)
            x_max = int(max([lm.x for lm in face_landmarks]) * w)
            y_min = int(min([lm.y for lm in face_landmarks]) * h)
            y_max = int(max([lm.y for lm in face_landmarks]) * h)
            cv2.rectangle(img_copy, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

            face_gesture = get_face_gesture(face_landmarks)
            if face_gesture:
                gesture_to_show = face_gesture
                cv2.putText(img_copy, f"Face: {face_gesture}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    if gesture_to_show:
        if current_meme != gesture_to_show:
            current_meme = gesture_to_show
            meme_path = os.path.join("memes", current_meme)
            
            if os.path.exists(meme_path):
                meme_img = cv2.imread(meme_path)
                if meme_img is not None:
                    meme_img = cv2.resize(meme_img, (500, 500))
                    cv2.imshow("Meme Display", meme_img)
            else:
                print(f"Внимание: Нет файла {meme_path}!")

    return img_copy

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        img = process_frame(frame)
        cv2.imshow("Camera", img)

        key = cv2.waitKey(1) & 0xFF
        if key == 27: 
            break
        elif key == ord('1'): 
            current_mode = "HAND"
        elif key == ord('2'): 
            current_mode = "FACE"
    else:
        break

cap.release()
cv2.destroyAllWindows()