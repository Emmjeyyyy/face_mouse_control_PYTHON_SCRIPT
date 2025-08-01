import cv2
import mediapipe as mp
import numpy as np
import time
import ctypes

# ===================== CONFIGURATION =====================
SENSITIVITY = 10.0
SMOOTHING = 0.5
LEFT_EYE_EAR_THRESH = 0.20
LEFT_EYE_EAR_CONSEC_FRAMES = 3
TARGET_FPS = 60
DEADZONE = 10
# ========================================================

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]

user32 = ctypes.windll.user32
screen_w = user32.GetSystemMetrics(0)
screen_h = user32.GetSystemMetrics(1)

# Exit button setup
EXIT_BTN_POS = (10, 420, 120, 470)  # (x1, y1, x2, y2)
exit_clicked = False

def eye_aspect_ratio(landmarks, eye_indices, image_shape):
    h, w = image_shape[:2]
    pts = [(int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h)) for i in eye_indices]
    A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    ear = (A + B) / (2.0 * C)
    return ear, pts

def move_mouse(x, y):
    user32.SetCursorPos(int(x), int(y))

def left_click():
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

def check_exit_button(event, x, y, flags, param):
    global exit_clicked
    x1, y1, x2, y2 = EXIT_BTN_POS
    if event == cv2.EVENT_LBUTTONDOWN and x1 <= x <= x2 and y1 <= y <= y2:
        print("Exit button clicked.")
        exit_clicked = True

class FaceTracker:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(refine_landmarks=True)
        self.drawing_spec = mp.solutions.drawing_utils.DrawingSpec(thickness=1, circle_radius=1)

    def get_face_landmarks(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if results.multi_face_landmarks:
            return results.multi_face_landmarks[0]
        return None

    def draw_landmarks(self, frame, landmarks):
        mp.solutions.drawing_utils.draw_landmarks(
            image=frame,
            landmark_list=landmarks,
            connections=self.mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.drawing_spec)

class MouseController:
    def __init__(self, screen_w, screen_h, sensitivity=SENSITIVITY, smoothing=SMOOTHING):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.sensitivity = sensitivity
        self.smoothing = smoothing
        self.prev_mouse = np.array([screen_w // 2, screen_h // 2], dtype=np.float32)
        self.center = None
        self.nose_history = []
        self.history_len = 5

    def calibrate(self, nose_pos):
        self.center = np.array(nose_pos, dtype=np.float32)

    def map_face_to_mouse(self, nose_pos):
        if self.center is None:
            self.calibrate(nose_pos)
        self.nose_history.append(nose_pos)
        if len(self.nose_history) > self.history_len:
            self.nose_history.pop(0)
        avg_nose = np.mean(self.nose_history, axis=0).astype(np.float32)
        offset = avg_nose - self.center.astype(np.float32)
        if np.linalg.norm(offset) < DEADZONE:
            offset = np.array([0.0, 0.0], dtype=np.float32)
        offset *= self.sensitivity
        offset = np.clip(offset, -self.screen_w // 2, self.screen_w // 2)
        target = np.array([self.screen_w // 2, self.screen_h // 2], dtype=np.float32) + offset
        target[0] = np.clip(target[0], 0, self.screen_w - 1)
        target[1] = np.clip(target[1], 0, self.screen_h - 1)
        smoothed = self.prev_mouse * self.smoothing + target * (1 - self.smoothing)
        self.prev_mouse = smoothed
        return smoothed.astype(int)

def main():
    global exit_clicked

    tracker = FaceTracker()
    mouse = MouseController(screen_w, screen_h)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cv2.namedWindow("Face Mouse Control")
    cv2.setMouseCallback("Face Mouse Control", check_exit_button)

    print("Press 'c' to calibrate (re-center). Press ESC to exit.")
    left_eye_closed_counter = 0
    left_eye_clicked = False
    prev_time = time.time()
    frame_count = 0
    fps = 0

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        landmarks = tracker.get_face_landmarks(frame)

        if landmarks:
            tracker.draw_landmarks(frame, landmarks)

            h, w, _ = frame.shape
            nose = landmarks.landmark[1]
            nose_pos = (int(nose.x * w), int(nose.y * h))
            mouse_pos = mouse.map_face_to_mouse(nose_pos)
            move_mouse(mouse_pos[0], mouse_pos[1])

            if mouse.center is not None:
                cv2.circle(frame, tuple(mouse.center.astype(int)), 5, (0, 255, 0), -1)

            left_ear, left_eye_pts = eye_aspect_ratio(landmarks, LEFT_EYE_IDX, frame.shape)
            for pt in left_eye_pts:
                cv2.circle(frame, pt, 2, (255, 0, 255), -1)

            if left_ear < LEFT_EYE_EAR_THRESH:
                left_eye_closed_counter += 1
            else:
                left_eye_closed_counter = 0
                left_eye_clicked = False

            if left_eye_closed_counter >= LEFT_EYE_EAR_CONSEC_FRAMES and not left_eye_clicked:
                left_click()
                left_eye_clicked = True
                cv2.putText(frame, 'Left Click!', (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        frame_count += 1
        if time.time() - prev_time >= 1.0:
            fps = frame_count
            frame_count = 0
            prev_time = time.time()
        cv2.putText(frame, f'FPS: {fps}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Draw the custom Exit button
        x1, y1, x2, y2 = EXIT_BTN_POS
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), -1)
        cv2.putText(frame, "EXIT", (x1 + 30, y2 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Face Mouse Control", frame)

        if exit_clicked:
            print("Exiting via button click.")
            break

        if cv2.getWindowProperty("Face Mouse Control", cv2.WND_PROP_VISIBLE) < 1:
            break

        if TARGET_FPS > 0:
            elapsed = time.time() - start_time
            delay = max(1.0 / TARGET_FPS - elapsed, 0)
            if delay > 0:
                time.sleep(delay)

        key = cv2.waitKey(1)
        if key == 27:
            break
        elif key == ord('c'):
            if landmarks:
                h, w, _ = frame.shape
                nose = landmarks.landmark[1]
                mouse.calibrate((int(nose.x * w), int(nose.y * h)))
                print("Calibrated.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
