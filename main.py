import cv2
import mediapipe as mp

# initialize mediapipe hand landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE
)

cap = cv2.VideoCapture(0)

tip_ids = [4, 8, 12, 16, 20]

with HandLandmarker.create_from_options(options) as landmarker:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame
        )

        result = landmarker.detect(mp_image)

        h, w, _ = frame.shape

        if result.hand_landmarks:
            for i, hand in enumerate(result.hand_landmarks):

                lm_list = []

                # get hand type (Left / Right)
                handedness = result.handedness[i][0].category_name

                for lm in hand:
                    lm_list.append((int(lm.x * w), int(lm.y * h)))

                fingers = []

                # -------------------------
                # FIXED THUMB LOGIC
                # -------------------------
                if handedness == "Right":
                    if lm_list[tip_ids[0]][0] > lm_list[tip_ids[0] - 1][0]:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                else:  # Left hand
                    if lm_list[tip_ids[0]][0] < lm_list[tip_ids[0] - 1][0]:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                # other fingers
                for j in range(1, 5):
                    if lm_list[tip_ids[j]][1] < lm_list[tip_ids[j] - 2][1]:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                total_fingers = fingers.count(1)

                # show finger count
                cv2.putText(frame, f'Fingers: {total_fingers}', (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

                # gestures
                if total_fingers == 0:
                    cv2.putText(frame, "STOP", (200, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

                elif total_fingers == 5:
                    cv2.putText(frame, "GO", (200, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

        cv2.imshow("Hand Gesture Step 1 Fixed", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()