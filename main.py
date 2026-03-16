import cv2
import numpy as np
import os
from datetime import datetime
import pandas as pd
from deepface import DeepFace

# Path to the directory containing student images
IMAGES_DIR = 'images'
ATTENDANCE_FILE = f"Attendance_{datetime.now().strftime('%Y-%m-%d')}.csv"

# Load Haar Cascade for fast face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def get_encoded_faces(images_dir):
    """
    Loads images from the given directory and returns their face embeddings 
    using DeepFace, along with corresponding student names based on filenames.
    """
    encoded_faces = []
    class_names = []
    
    if not os.path.exists(images_dir):
        print(f"Directory '{images_dir}' not found. Creating it...")
        os.makedirs(images_dir)
        print(f"Please place student images in the '{images_dir}' directory and restart.")
        return [], []

    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print(f"No valid image files found in '{images_dir}'.")
        print("Please add images (e.g., student_name.jpg) and try again.")
        return [], []

    print("Loading and encoding known faces using DeepFace...")
    for file in image_files:
        path = os.path.join(images_dir, file)
        try:
            # We use Facenet which is fast and accurate
            result = DeepFace.represent(img_path=path, model_name="Facenet", enforce_detection=False)
            if result and len(result) > 0:
                encoded_faces.append(result[0]['embedding'])
                
                # Fix name if there are multiple extensions like .jpg.jpeg
                filename = file
                while "." in filename:
                    filename = os.path.splitext(filename)[0]
                class_names.append(filename.title())
        except Exception as e:
            print(f"Warning: Could not encode {file}. Error: {e}")
            
    print(f"Successfully loaded {len(class_names)} known faces.")
    return encoded_faces, class_names


def mark_attendance(name):
    """
    Logs the identified student's name along with the current timestamp into a daily CSV file.
    """
    if not os.path.isfile(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=['Name', 'Time'])
        df.to_csv(ATTENDANCE_FILE, index=False)

    df = pd.read_csv(ATTENDANCE_FILE)
    
    if name not in df['Name'].values:
        time_now = datetime.now().strftime('%H:%M:%S')
        new_row = {'Name': name, 'Time': time_now}
        
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"Marked attendance for: {name} at {time_now}")


def cosine_similarity(a, b):
    # Calculate cosine distance
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    encoded_face_known, class_names = get_encoded_faces(IMAGES_DIR)

    if not encoded_face_known:
        print("Exiting: No known faces to compare against.")
        return

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        return

    print("Starting webcam. Press 'o' to quit.")
    
    # Process every Nth frame to avoid lag
    frame_count = 0

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read from the webcam. Exiting...")
            break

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
            
            # Only run heavy embedding extraction every 5 frames or if we have a good face crop
            if frame_count % 5 == 0 and face_roi.size > 0:
                try:
                    # Represent the detected face using DeepFace
                    curr_result = DeepFace.represent(img_path=face_roi, model_name="Facenet", enforce_detection=False)
                    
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
                        
                        # Print debug info to console
                        print(f"Debug: Best match {class_names[best_match_idx]} with sim={highest_sim:.2f}")
                        
                        # Threshold for Facenet cosine similarity lowered to 0.50 to be more forgiving of webcam conditions
                        if highest_sim > 0.50:
                            name = class_names[best_match_idx].upper()
                            color = (0, 255, 0) # Green for matched
                            mark_attendance(name)
                except Exception as e:
                    pass

            # Ensure we draw the box
            cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(img, (x, y - 35), (x+w, y), color, cv2.FILLED)
            cv2.putText(img, name, (x + 6, y - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Face Recognition Attendance System', img)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('o'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

