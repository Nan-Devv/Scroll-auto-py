import cv2
import mediapipe as mp
import pyautogui
import time

model_path = "hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

cap = cv2.VideoCapture(0)

last_index = None
last_middle = None
last_scroll = 0
cooldown = 0.45
movement = 0.02

# ===== tambahan zoom =====
last_pinch = None
zoom_cooldown = 0.6
last_zoom = 0
zoom_threshold = 0.06
# ========================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect_for_video(
            mp_image,
            int(time.time() * 1000)
        )

        if result.hand_landmarks and result.handedness:

            hand = result.hand_landmarks[0]

            # tangan kanan (kamera mirror)
            hand_type = result.handedness[0][0].category_name

            if hand_type == "Left":

                index_y = hand[8].y
                middle_y = hand[12].y

                # ===== logika zoom =====
                thumb_x = hand[4].x
                thumb_y = hand[4].y
                pinky_x = hand[20].x
                pinky_y = hand[20].y

                pinch = ((thumb_x - pinky_x) ** 2 + (thumb_y - pinky_y) ** 2) ** 0.5

                if last_pinch is not None:
                    now = time.time()
                    diff_pinch = pinch - last_pinch

                    # Zoom IN
                    if diff_pinch > zoom_threshold and now - last_zoom > zoom_cooldown:
                        pyautogui.hotkey('ctrl', '+')
                        last_zoom = now

                    # Zoom OUT
                    elif diff_pinch < -zoom_threshold and now - last_zoom > zoom_cooldown:
                        pyautogui.hotkey('ctrl', '-')
                        last_zoom = now

                last_pinch = pinch
                # =======================

                now = time.time()

                if last_index is not None:
                    diff_index = index_y - last_index
                    diff_middle = middle_y - last_middle

                    # telunjuk = scroll bawah
                    if abs(diff_index) > movement and now - last_scroll > cooldown:
                        pyautogui.press('pagedown')
                        last_scroll = now

                    # jari tengah = scroll atas
                    elif abs(diff_middle) > movement and now - last_scroll > cooldown:
                        pyautogui.press('pageup')
                        last_scroll = now

                last_index = index_y
                last_middle = middle_y

        cv2.imshow("Nan Dev", frame)

        # tekan ESC untuk keluar
        if cv2.waitKey(1) == 27:
            break

cap.release()
cv2.destroyAllWindows()