from flask import Flask, render_template, Response, jsonify, request, send_file
import cv2
import numpy as np
import os
import time
from datetime import datetime
import pandas as pd
from deepface import DeepFace
import werkzeug
import requests
from pymongo import MongoClient

app = Flask(__name__)

# System Settings (Can be updated via UI later)
SETTINGS = {
    "camera_source": 0, # 0, 1 for webcams, or 'http://ip:port/video' for IP streams
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "mongo_uri": ""
}

# Path to the directory containing student images
IMAGES_DIR = 'images'

# Load Haar Cascades for face and mouth (mask detection)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_mcs_mouth.xml')

# Global variables for caching
encoded_face_known = []
class_names = []
camera = None
current_camera_source = None

def get_attendance_file():
    return f"Attendance_{datetime.now().strftime('%Y-%m-%d')}.csv"

def get_encoded_faces(images_dir):
    """
    Loads images from the given directory and returns their face embeddings 
    using DeepFace, along with corresponding student names based on filenames.
    """
    enc_faces = []
    c_names = []
    
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
        return enc_faces, c_names

    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    for file in image_files:
        path = os.path.join(images_dir, file)
        try:
            # We use Facenet which is fast and accurate, and MTCNN detector which handles tough angles better
            result = DeepFace.represent(img_path=path, model_name="Facenet", detector_backend="mtcnn", enforce_detection=False)
            if result and len(result) > 0:
                enc_faces.append(result[0]['embedding'])
                
                # Fix name if there are multiple extensions like .jpg.jpeg
                filename = file
                while "." in filename:
                    filename = os.path.splitext(filename)[0]
                c_names.append(filename.title())
        except Exception as e:
            print(f"Warning: Could not encode {file}. Error: {e}")
            
    return enc_faces, c_names

def get_db_collection():
    if SETTINGS["mongo_uri"]:
        try:
            client = MongoClient(SETTINGS["mongo_uri"], serverSelectionTimeoutMS=2000)
            db = client['AuraVisionDB']
            return db['Attendance']
        except Exception as e:
            print(f"MongoDB Connection Error: {e}")
    return None

def send_telegram_notification(message):
    token = SETTINGS["telegram_bot_token"]
    chat_id = SETTINGS["telegram_chat_id"]
    if token and chat_id:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        try:
            requests.post(url, data={'chat_id': chat_id, 'text': message, 'parse_mode': 'Markdown'}, timeout=2)
        except Exception as e:
            print(f"Telegram Error: {e}")

def mark_attendance(name, mask_status):
    """
    Logs student's name, date, time, and mask status into daily CSV and Cloud DB.
    Only logs them exactly ONCE per day.
    """
    date_now = datetime.now().strftime('%Y-%m-%d')
    time_now = datetime.now().strftime('%H:%M:%S')
    attendance_file = get_attendance_file()
    
    if not os.path.isfile(attendance_file):
        df = pd.DataFrame(columns=['Date', 'Time', 'Name', 'Status', 'Mask'])
        df.to_csv(attendance_file, index=False)

    df = pd.read_csv(attendance_file)
    
    # EXACTLY ONCE PER DAY LOGIC
    if name not in df['Name'].values:
        # 1. Local CSV Save
        new_row = {'Date': date_now, 'Time': time_now, 'Name': name, 'Status': 'Present', 'Mask': mask_status}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(attendance_file, index=False)
        
        # 2. Cloud DB Save
        collection = get_db_collection()
        if collection is not None:
            try:
                collection.insert_one(new_row.copy())
            except Exception as e:
                print("Failed to save to MongoDB:", e)
                
        # 3. Mobile Notification
        icon = "😷" if mask_status == "Mask On" else "❌"
        msg = f"*New Attendance*\n👤 {name}\n⏰ {time_now}\n{icon} {mask_status}"
        send_telegram_notification(msg)
        
        print(f"Marked attendance for: {name} at {time_now} ({mask_status})")
        return True
    return False

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def make_error_frame(message="Camera not available"):
    """Returns a JPEG-encoded error image to display in the browser."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, message, (50, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2)
    cv2.putText(frame, "Check camera connection & restart server.", (30, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    _, buf = cv2.imencode('.jpg', frame)
    return buf.tobytes()

def generate_frames():
    global camera, encoded_face_known, class_names, current_camera_source
    
    # Resolve camera source
    src = SETTINGS.get("camera_source", 0)
    try:
        src = int(src)
    except:
        pass  # It's a string URL
        
    # Open or re-open camera if source changed
    if camera is None or current_camera_source != src:
        if camera is not None:
            camera.release()
        camera = cv2.VideoCapture(src, cv2.CAP_DSHOW)  # CAP_DSHOW avoids blank frames on Windows
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        current_camera_source = src

    if not camera.isOpened():
        err = make_error_frame(f"Cannot open camera source: {src}")
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + err + b'\r\n')
        return

    frame_count = 0
    fail_count = 0

    while True:
        success, img = camera.read()
        if not success:
            fail_count += 1
            if fail_count > 10:
                # Too many failures — yield an error frame and try to reconnect
                err = make_error_frame("Camera read error. Reconnecting...")
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + err + b'\r\n')
                camera.release()
                camera = cv2.VideoCapture(current_camera_source, cv2.CAP_DSHOW)
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                fail_count = 0
            time.sleep(0.1)
            continue
        fail_count = 0  # reset on success

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Fast face detection using Haar Cascades, lower minSize to detect smaller faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

        for (x, y, w, h) in faces:
            # Add some padding around the face
            padding = 20
            y1 = max(0, y - padding)
            y2 = min(img.shape[0], y + h + padding)
            x1 = max(0, x - padding)
            x2 = min(img.shape[1], x + w + padding)
            
            face_roi = img[y1:y2, x1:x2]
            
            name = "UNKNOWN"
            color = (0, 0, 255) # Red for unknown
            background_color = (0, 0, 150)
            
            # --- MASK DETECTION LOGIC ---
            # Search for a mouth in the lower half of the detected face
            roi_gray = gray[y+(h//2):y+h, x:x+w]
            mouths = mouth_cascade.detectMultiScale(roi_gray, 1.5, 11)
            
            # If no mouth is found in the lower half of the face, it's highly likely they are wearing a mask
            mask_status = "Mask On" if len(mouths) == 0 else "Mask Off"
            mask_color = (0, 255, 0) if mask_status == "Mask On" else (0, 0, 255)
            
            # Draw tiny mask status dot
            cv2.circle(img, (x + w - 15, y + 15), 6, mask_color, -1)
            
            # Only run heavy embedding extraction every 5 frames or if we have a good face crop
            if frame_count % 5 == 0 and face_roi.size > 0 and len(encoded_face_known) > 0:
                try:
                    # Represent the detected face using DeepFace
                    curr_result = DeepFace.represent(img_path=face_roi, model_name="Facenet", detector_backend="mtcnn", enforce_detection=False)
                    
                    if curr_result and len(curr_result) > 0:
                        curr_embedding = curr_result[0]['embedding']
                        
                        # Find the best match
                        best_match_idx = -1
                        highest_sim = -1
                        
                        for i, known_emb in enumerate(encoded_face_known):
                            sim = cosine_similarity(curr_embedding, known_emb)
                            if sim > highest_sim:
                                highest_sim = sim
                                best_match_idx = i
                        
                        # Threshold for Facenet cosine similarity lowered to 0.50 to be more forgiving of webcam conditions
                        if highest_sim > 0.50:
                            name = class_names[best_match_idx].upper()
                            color = (0, 255, 0) # Green for matched
                            background_color = (0, 150, 0)
                            mark_attendance(name, mask_status)
                except Exception as e:
                    pass

            # Design: Modern elegant bounding boxes 
            # Draw corners instead of full box for a more premium "scanner" look
            length = 20
            thickness = 3
            
            # Top Left
            cv2.line(img, (x, y), (x + length, y), color, thickness)
            cv2.line(img, (x, y), (x, y + length), color, thickness)
            # Top Right
            cv2.line(img, (x + w, y), (x + w - length, y), color, thickness)
            cv2.line(img, (x + w, y), (x + w, y + length), color, thickness)
            # Bottom Left
            cv2.line(img, (x, y + h), (x + length, y + h), color, thickness)
            cv2.line(img, (x, y + h), (x, y + h - length), color, thickness)
            # Bottom Right
            cv2.line(img, (x + w, y + h), (x + w - length, y + h), color, thickness)
            cv2.line(img, (x + w, y + h), (x + w, y + h - length), color, thickness)
            
            # Draw semi-transparent background for name badge
            overlay = img.copy()
            cv2.rectangle(overlay, (x, y + h), (x + w, y + h + 35), background_color, cv2.FILLED)
            # blend the overlay with the original image
            cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
            
            # Put text
            font_scale = 0.6 if w < 150 else 0.8
            cv2.putText(img, name, (x + 5, y + h + 25), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), 1)

        frame_count += 1
        
        # Encode the frame in JPEG format
        ret, buffer = cv2.imencode('.jpg', img)
        frame = buffer.tobytes()
        
        # Yield the frame in byte format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/attendance')
def get_attendance():
    """API endpoint to get today's attendance in JSON format."""
    attendance_file = get_attendance_file()
    if not os.path.isfile(attendance_file):
        return jsonify([])
        
    df = pd.read_csv(attendance_file)
    # Return as list of dictionaries
    records = df.to_dict('records')
    # Sort with newest at the top
    records.reverse()
    return jsonify(records)

@app.route('/api/chart_data')
def get_chart_data():
    """API endpoint for Chart.js real-time graph."""
    attendance_file = get_attendance_file()
    if not os.path.isfile(attendance_file):
        return jsonify({"labels": [], "mask_on": [], "mask_off": []})
        
    df = pd.read_csv(attendance_file)
    
    # Process time buckets (grouped by Hour)
    # E.g. 09:15:00 -> 09:00
    df['Hour'] = pd.to_datetime(df['Time']).dt.strftime('%I %p')
    
    # Count Mask On vs Mask Off per hour
    summary = df.groupby(['Hour', 'Mask']).size().unstack(fill_value=0)
    
    # Reindex missing columns if needed
    if 'Mask On' not in summary: summary['Mask On'] = 0
    if 'Mask Off' not in summary: summary['Mask Off'] = 0
    
    # Optional sorting by time
    labels = list(summary.index)
    
    data = {
        "labels": labels,
        "mask_on": summary['Mask On'].tolist(),
        "mask_off": summary['Mask Off'].tolist()
    }
    return jsonify(data)

@app.route('/api/settings', methods=['GET', 'POST'])
def manage_settings():
    """API to get/update global settings like Mongo URI, Telegram Tokens, and Camera Source."""
    global current_camera_source
    if request.method == 'POST':
        data = request.json
        SETTINGS["camera_source"] = data.get("camera_source", 0)
        SETTINGS["telegram_bot_token"] = data.get("telegram_bot_token", "")
        SETTINGS["telegram_chat_id"] = data.get("telegram_chat_id", "")
        SETTINGS["mongo_uri"] = data.get("mongo_uri", "")
        return jsonify({"status": "success", "message": "Settings updated!"})
    return jsonify(SETTINGS)

@app.route('/api/register', methods=['POST'])
def register_student():
    """API endpoint to handle image upload for a new student."""
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image part"}), 400
    
    file = request.files['image']
    student_name = request.form.get('name', '').strip()
    
    if file.filename == '' or not student_name:
        return jsonify({"status": "error", "message": "Missing image or name"}), 400
    
    # Secure the filename and set extension
    ext = os.path.splitext(file.filename)[1]
    if not ext:
        ext = '.jpg'
        
    safe_name = werkzeug.utils.secure_filename(student_name) + ext
    save_path = os.path.join(IMAGES_DIR, safe_name)
    
    try:
        if not os.path.exists(IMAGES_DIR):
            os.makedirs(IMAGES_DIR)
        file.save(save_path)
        
        # Trigger an automatic reload
        global encoded_face_known, class_names
        encoded_face_known, class_names = get_encoded_faces(IMAGES_DIR)
        
        return jsonify({"status": "success", "message": f"Successfully registered {student_name}!"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/reports')
def list_reports():
    """Returns a list of all CSV attendance files in the project."""
    files = [f for f in os.listdir('.') if f.startswith('Attendance_') and f.endswith('.csv')]
    # Sort descending so newest is first
    files.sort(reverse=True)
    
    reports = []
    for f in files:
        # Extract date
        date_str = f.replace('Attendance_', '').replace('.csv', '')
        size = os.path.getsize(f)
        reports.append({
            "filename": f,
            "date": date_str,
            "size_kb": round(size / 1024, 2)
        })
    return jsonify(reports)

@app.route('/api/download/<filename>')
def download_report(filename):
    """Allows downloading a specific report."""
    safe_name = werkzeug.utils.secure_filename(filename)
    if os.path.exists(safe_name) and safe_name.endswith('.csv'):
        return send_file(safe_name, as_attachment=True)
    return "File not found", 404

@app.route('/api/reload_faces')
def reload_faces():
    """API endpoint to reload encodings if a new image was added externally."""
    global encoded_face_known, class_names
    encoded_face_known, class_names = get_encoded_faces(IMAGES_DIR)
    return jsonify({"status": "success", "count": len(class_names)})

if __name__ == '__main__':
    # Initial load of faces
    print("Loading faces for the first time...")
    encoded_face_known, class_names = get_encoded_faces(IMAGES_DIR)
    print("Faces loaded successfully. Starting server.")
    
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
