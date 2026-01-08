from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np

app = Flask(__name__)

# --- CONFIGURATION ---
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose(model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# --- GLOBAL STATE ---
current_status = {
    "reps": 0,
    "feedback": "Stand in frame",
    "stage": "down",
    "angle": 0,
    "correct": True
}

def calculate_angle(a, b, c):
    """Calculates angle between three points."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360-angle
        
    return angle

def gen_frames():
    global current_status
    cap = cv2.VideoCapture(0)
    
    # Session variables
    rep_count = 0
    stage = "down"
    last_feedback = "Start!"

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Process Frame
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        elbow_angle = 0
        correct_rep = True

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # Get Coordinates (Right Arm)
            shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
            wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]

            # Visibility check
            if shoulder.visibility > 0.5 and elbow.visibility > 0.5 and wrist.visibility > 0.5:
                
                shoulder_coord = [shoulder.x, shoulder.y]
                elbow_coord = [elbow.x, elbow.y]
                wrist_coord = [wrist.x, wrist.y]

                elbow_angle = calculate_angle(shoulder_coord, elbow_coord, wrist_coord)

                # --- LOGIC ---
                # 1. Reset Phase (Extension)
                if elbow_angle > 150:
                    stage = "down"
                    last_feedback = "Extend fully"

                # 2. Count Phase (Flexion)
                if elbow_angle < 50 and stage == "down":
                    stage = "up"
                    rep_count += 1
                    last_feedback = "Perfect Rep"
                
                # 3. Form Check (Elbow Stability)
                if abs(shoulder.y - elbow.y) < 0.05: 
                    last_feedback = "Fix Elbow"
                    correct_rep = False
                else:
                    correct_rep = True
            
            # --- PROFESSIONAL DRAWING ---
            # Style: Clinical/Clean (White dots, Steel Blue lines)
            mp_draw.draw_landmarks(
                image, 
                results.pose_landmarks, 
                mp_pose.POSE_CONNECTIONS,
                # Landmark (Joints) Style: White, small radius
                mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2),
                # Connection (Bones) Style: Steel Blue (BGR format)
                mp_draw.DrawingSpec(color=(235, 206, 135), thickness=2, circle_radius=2)
            )

        # Update Status
        current_status = {
            "reps": rep_count,
            "feedback": last_feedback,
            "stage": stage,
            "angle": int(elbow_angle),
            "correct": correct_rep
        }

        ret, buffer = cv2.imencode('.jpg', image)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    return jsonify(current_status)

if __name__ == "__main__":
    app.run(debug=True, threaded=True)