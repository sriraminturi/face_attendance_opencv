import cv2
import os
import numpy as np
from .models import Student
from django.conf import settings
import csv
import datetime
import pickle


CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


FACES_DIR = os.path.join(settings.MEDIA_ROOT, "faces")
TRAINER_PATH = os.path.join(settings.MEDIA_ROOT, "trainer.yml")
ATTENDANCE_CSV = os.path.join(settings.MEDIA_ROOT, "attendance.csv")
LABELS_MAP_PATH = os.path.join(settings.MEDIA_ROOT, "labels_map.pkl")  # New mapping file

os.makedirs(FACES_DIR, exist_ok=True)



def capture_face_images(roll_no, samples=5):
    cap = cv2.VideoCapture(0)
    saved_paths = []
    count = 0

    while count < samples:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 6, minSize=(80,80))
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200,200))
            path = os.path.join(FACES_DIR, f"{roll_no}_{count}.png")
            cv2.imwrite(path, face_img)
            saved_paths.append(path)
            count += 1

        cv2.imshow("Register Face - Press q to cancel", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return saved_paths if saved_paths else None



def train_recognizer():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces = []
    labels = []

    students = Student.objects.all()

    
    label_map = {}  
    roll_no_to_label = {}  
    current_label = 0

    for student in students:
        try:
            roll_no_str = str(student.roll_no)
        except:
            roll_no_str = str(abs(hash(student.roll_no)) % 100000)

        imgs = [f for f in os.listdir(FACES_DIR) if f.startswith(roll_no_str)]
        if not imgs:
            continue

       
        if roll_no_str not in roll_no_to_label:
            roll_no_to_label[roll_no_str] = current_label
            label_map[current_label] = roll_no_str
            current_label += 1

        label = roll_no_to_label[roll_no_str]

        for f in imgs:
            path = os.path.join(FACES_DIR, f)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(label)

    if not faces:
        return False

    recognizer.train(faces, np.array(labels))
    recognizer.write(TRAINER_PATH)

    
    with open(LABELS_MAP_PATH, "wb") as f:
        pickle.dump(label_map, f)

    return True



def register_face(name, roll_no):
    try:
        numeric_roll = int(roll_no)
    except:
        numeric_roll = str(abs(hash(roll_no)) % 100000)

    saved_paths = capture_face_images(numeric_roll)
    if not saved_paths:
        return False, "Face not captured"

    student, created = Student.objects.get_or_create(
        roll_no=numeric_roll,
        defaults={'name': name, 'image_path': saved_paths[0]}
    )
    if not created:
        student.name = name
        student.image_path = saved_paths[0]
        student.save()

    trained = train_recognizer()
    return True, "Registered and trained" if trained else (True, "Registered but not enough data")



def mark_attendance(recognizer_threshold=70, auto_register=True):
    """
    Capture a frame, recognize student faces, mark attendance.
    recognizer_threshold: lower = more strict, higher = more lenient
    auto_register: if True, unknown faces are added to DB
    """
    if not os.path.exists(TRAINER_PATH):
        return False, "Recognizer not trained"

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_PATH)

   
    if not os.path.exists(LABELS_MAP_PATH):
        return False, "Label map not found, please retrain"
    with open(LABELS_MAP_PATH, "rb") as f:
        label_map = pickle.load(f)

    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return False, "Camera not available"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 6, minSize=(80,80))
    result = "No face detected"

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200,200))
        label, confidence = recognizer.predict(face_img)
        
        
        print(f"Predicted label: {label}, confidence: {confidence}")

        if confidence < recognizer_threshold:
           
            roll = label_map.get(label, None)
            if roll is None:
                result = "Unknown label detected"
                continue

            try:
                student = Student.objects.get(roll_no=roll)
            except Student.DoesNotExist:
                if auto_register:
                    auto_name = f"Student_{roll}"
                    saved_paths = capture_face_images(roll, samples=3)
                    student = Student.objects.create(
                        name=auto_name,
                        roll_no=roll,
                        image_path=saved_paths[0] if saved_paths else ""
                    )
                    
                    train_recognizer()
                    result = f"Unknown student auto-registered as {student.name}"
                    cap.release()
                    cv2.destroyAllWindows()
                    return True, result
                else:
                    result = "Recognized, but student not in DB"
                    continue

            
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            os.makedirs(os.path.dirname(ATTENDANCE_CSV), exist_ok=True)
            write_header = not os.path.exists(ATTENDANCE_CSV)
            with open(ATTENDANCE_CSV, "a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(["timestamp","name","roll_no","confidence"])
                writer.writerow([now, student.name, student.roll_no, confidence])

            result = f"Attendance marked for {student.name} ({student.roll_no})"
            cap.release()
            cv2.destroyAllWindows()
            return True, result
        else:
            result = f"Face not confident enough ({confidence:.2f})"

    cap.release()
    cv2.destroyAllWindows()
    return False, result



def write_test_attendance():
    path = ATTENDANCE_CSV
    os.makedirs(os.path.dirname(path), exist_ok=True)  

    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "name", "roll_no", "confidence"])

    
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["2025-09-12 22:45:00", "Test User", "9999", "30.0"])

    return f"Test attendance record written at {path}"
