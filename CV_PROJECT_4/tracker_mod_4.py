import cv2
import mediapipe as mp
import numpy as np
import os
from collections import deque

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

BOWLING_ARM = "right"   # change to "left" if needed

CHUCKING_LIMIT = 15
SHOULDER_HEIGHT_TOLERANCE = 35
TRAIL_LENGTH = 25
SMOOTHING_FRAMES = 5


def lm_to_px(lm, frame_shape):
    h, w = frame_shape[:2]
    return int(lm.x * w), int(lm.y * h)


def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm == 0:
        return 0

    cosine = np.dot(ba, bc) / norm
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def get_arm_landmarks(pose_landmarks, side, frame_shape):
    if side == "right":
        shoulder_lm = mp_pose.PoseLandmark.RIGHT_SHOULDER
        elbow_lm = mp_pose.PoseLandmark.RIGHT_ELBOW
        wrist_lm = mp_pose.PoseLandmark.RIGHT_WRIST
    else:
        shoulder_lm = mp_pose.PoseLandmark.LEFT_SHOULDER
        elbow_lm = mp_pose.PoseLandmark.LEFT_ELBOW
        wrist_lm = mp_pose.PoseLandmark.LEFT_WRIST

    shoulder = lm_to_px(pose_landmarks.landmark[shoulder_lm], frame_shape)
    elbow = lm_to_px(pose_landmarks.landmark[elbow_lm], frame_shape)
    wrist = lm_to_px(pose_landmarks.landmark[wrist_lm], frame_shape)

    return shoulder, elbow, wrist


def wrist_at_shoulder_height(shoulder, wrist):
    return abs(wrist[1] - shoulder[1]) <= SHOULDER_HEIGHT_TOLERANCE


def draw_hand_tracking(frame, hand_landmarks_list):
    if not hand_landmarks_list:
        return

    h, w = frame.shape[:2]

    for hand in hand_landmarks_list:
        for connection in mp_hands.HAND_CONNECTIONS:
            s = hand.landmark[connection[0]]
            e = hand.landmark[connection[1]]

            cv2.line(
                frame,
                (int(s.x * w), int(s.y * h)),
                (int(e.x * w), int(e.y * h)),
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

        for idx, lm in enumerate(hand.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)

            if idx in {4, 8, 12, 16, 20}:
                color = (0, 0, 255)
                radius = 6
            else:
                color = (0, 255, 0)
                radius = 4

            cv2.circle(frame, (cx, cy), radius, color, -1)


def draw_trail(frame, trail):
    pts = list(trail)

    if len(pts) < 2:
        return

    for i in range(1, len(pts)):
        cv2.line(frame, pts[i - 1], pts[i], (0, 255, 80), 4, cv2.LINE_AA)


def reset_state():
    return {
        "waiting_for_shoulder_height": True,
        "measuring": False,
        "released": False,
        "start_angle": None,
        "release_angle": None,
        "extension": 0,
        "angle_history": deque(maxlen=SMOOTHING_FRAMES),
        "status": "WAITING"
    }


def main():
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.9,
        min_tracking_confidence=0.9
    )

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.9,
        min_tracking_confidence=0.9
    )

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cv2.namedWindow("Chucking Detector", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Chucking Detector", 1280, 720)

    state = reset_state()
    wrist_trail = deque(maxlen=TRAIL_LENGTH)

    print("Chucking detector active.")
    print("Press SPACE at ball release.")
    print("Press R to reset.")
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        pose_results = pose.process(rgb)
        hand_results = hands.process(rgb)

        draw_hand_tracking(frame, hand_results.multi_hand_landmarks)

        if pose_results.pose_landmarks:
            shoulder, elbow, wrist = get_arm_landmarks(
                pose_results.pose_landmarks,
                BOWLING_ARM,
                frame.shape
            )

            raw_angle = calculate_angle(shoulder, elbow, wrist)

            state["angle_history"].append(raw_angle)
            angle = sum(state["angle_history"]) / len(state["angle_history"])

            wrist_trail.append(wrist)

            cv2.line(frame, shoulder, elbow, (255, 255, 0), 4, cv2.LINE_AA)
            cv2.line(frame, elbow, wrist, (255, 255, 0), 4, cv2.LINE_AA)

            cv2.circle(frame, shoulder, 6, (0, 255, 0), -1)
            cv2.circle(frame, wrist, 6, (255, 0, 255), -1)

            draw_trail(frame, wrist_trail)

            if state["waiting_for_shoulder_height"]:
                state["status"] = "WAITING FOR SHOULDER HEIGHT"

                if wrist_at_shoulder_height(shoulder, wrist):
                    state["waiting_for_shoulder_height"] = False
                    state["measuring"] = True
                    state["start_angle"] = angle
                    state["status"] = "MEASURING UNTIL RELEASE"

            if state["measuring"]:
                state["extension"] = max(0, angle - state["start_angle"])
                state["status"] = "PRESS SPACE AT RELEASE"

            if state["released"]:
                if state["extension"] > CHUCKING_LIMIT:
                    state["status"] = "ILLEGAL ACTION"
                    color = (0, 0, 255)
                else:
                    state["status"] = "LEGAL ACTION"
                    color = (255, 255, 255)
            else:
                if state["extension"] > CHUCKING_LIMIT:
                    color = (0, 0, 255)
                else:
                    color = (255, 255, 255)

            cv2.circle(frame, elbow, 34, color, 3, cv2.LINE_AA)
            cv2.circle(frame, elbow, 8, color, -1, cv2.LINE_AA)

            cv2.putText(
                frame,
                f"{angle:.1f} deg",
                (elbow[0] + 40, elbow[1] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Extension: +{state['extension']:.1f} deg",
                (elbow[0] + 40, elbow[1] + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

            cv2.putText(
                frame,
                state["status"],
                (elbow[0] + 40, elbow[1] + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        cv2.putText(
            frame,
            f"Bowling arm: {BOWLING_ARM.upper()} | SPACE = release | R = reset | Q = quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        cv2.imshow("Chucking Detector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('r'):
            state = reset_state()
            wrist_trail.clear()

        elif key == 32:
            if state["measuring"]:
                state["measuring"] = False
                state["released"] = True
                state["release_angle"] = angle
                state["extension"] = max(
                    0,
                    state["release_angle"] - state["start_angle"]
                )

    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    hands.close()


if __name__ == "__main__":
    main()