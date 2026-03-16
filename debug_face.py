import cv2
from deepface import DeepFace

img_path = r"c:\Users\adith\OneDrive\Desktop\face\images\chaithra.jpeg"

print(f"Testing image: {img_path}")

try:
    # Try representation with OpenCV (default) detector
    result = DeepFace.represent(img_path=img_path, model_name="Facenet", detector_backend="opencv", enforce_detection=True)
    print(f"OpenCV backend: Success! Found {len(result)} face(s).")
except Exception as e:
    print(f"OpenCV backend error with enforce_detection=True: {e}")

try:
    # Try representation with RetinaFace (better for difficult angles/lighting)
    result = DeepFace.represent(img_path=img_path, model_name="Facenet", detector_backend="retinaface", enforce_detection=True)
    print(f"RetinaFace backend: Success! Found {len(result)} face(s).")
except Exception as e:
    print(f"RetinaFace backend error with enforce_detection=True: {e}")

try:
    # Try representation with MTCNN (also very robust)
    result = DeepFace.represent(img_path=img_path, model_name="Facenet", detector_backend="mtcnn", enforce_detection=True)
    print(f"MTCNN backend: Success! Found {len(result)} face(s).")
except Exception as e:
    print(f"MTCNN backend error with enforce_detection=True: {e}")

try:
    # Try with enforce_detection=False (DeepFace will just encode the whole image if no face found)
    result = DeepFace.represent(img_path=img_path, model_name="Facenet", enforce_detection=False)
    print(f"With enforce_detection=False: extracted {len(result[0]['embedding'])} dimensional embedding.")
except Exception as e:
    print(f"Error extracting embedding with enforce_detection=False: {e}")

# Let's check what Haar cascade sees without DeepFace wrapper
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
img = cv2.imread(img_path)
if img is not None:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Try a few different configurations
    faces1 = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    print(f"Raw Haar Cascade (standard) found {len(faces1)} faces.")
    
    faces2 = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))
    print(f"Raw Haar Cascade (sensitive) found {len(faces2)} faces.")
else:
    print("Could not read image with cv2.imread")
