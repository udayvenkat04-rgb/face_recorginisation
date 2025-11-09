import cv2
import numpy as np
import os
from datetime import datetime

# This script uses OpenCV Haar cascades for face detection and LBPH for recognition.
# Requires: python -m pip install opencv-contrib-python numpy

# --- Configuration ---
KNOWN_FACES_DIR = 'known_faces'
MODEL_FILE = 'lbph_model.xml'
LABELS_FILE = 'labels.npy'
ATTENDANCE_FILE = 'attendance.csv'
HAAR_CASCADE = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
LBPH_THRESHOLD = 70.0  # lower = more confident
LAST_RUN_FILE = 'last_run.txt'
VERBOSE = True  # set to True to print debug info (label/confidence)
FACE_SIZE = (200, 200)  # consistent face size for training & prediction

os.makedirs(KNOWN_FACES_DIR, exist_ok=True)


def ensure_opencv_face_module():
    # OpenCV face module is part of opencv-contrib-python
    if not hasattr(cv2, 'face'):
        raise RuntimeError(
            'OpenCV `face` module is missing. Install opencv-contrib-python:\n'
            'python -m pip install opencv-contrib-python numpy'
        )


def load_training_data(folder):
    """
    Scans KNOWN_FACES_DIR for images named like <name>_X.jpg (or any filename),
    detects the largest face in each image, resizes to FACE_SIZE, and returns
    (faces, labels, id_to_name_map).
    """
    cascade = cv2.CascadeClassifier(HAAR_CASCADE)
    faces = []
    labels = []
    name_to_label = {}
    next_label = 0

    for fname in os.listdir(folder):
        fpath = os.path.join(folder, fname)
        if not os.path.isfile(fpath):
            continue
        name = os.path.splitext(fname)[0]
        # allow filenames like 'alice_1.jpg' to map to 'alice'
        name = name.split('_')[0]

        img = cv2.imread(fpath)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(rects) == 0:
            # no face found; skip
            if VERBOSE:
                print(f'No face detected in {fpath}, skipping.')
            continue
        # choose the largest detected face
        x, y, w, h = max(rects, key=lambda r: r[2] * r[3])
        face_roi = gray[y:y + h, x:x + w]
        # resize to consistent size
        face_resized = cv2.resize(face_roi, FACE_SIZE)

        if name not in name_to_label:
            name_to_label[name] = next_label
            next_label += 1
        label_id = name_to_label[name]

        faces.append(face_resized)
        labels.append(label_id)

    # convert to id->name map
    id_to_name = {v: k for k, v in name_to_label.items()}
    return faces, labels, id_to_name


def train_and_save_lbph(folder):
    ensure_opencv_face_module()
    faces, labels, id_to_name = load_training_data(folder)
    if not faces:
        print('No training faces found in', folder)
        return None, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_FILE)
    # create ordered label list by label id (0..n-1)
    ordered = [id_to_name[i] for i in range(len(id_to_name))]
    np.save(LABELS_FILE, np.array(ordered, dtype=object), allow_pickle=True)
    print(f'Trained LBPH model with {len(ordered)} labels: {ordered}')
    return recognizer, ordered


def load_lbph():
    ensure_opencv_face_module()
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELS_FILE):
        return None, None
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)
    labels = list(np.load(LABELS_FILE, allow_pickle=True))
    return recognizer, labels


def mark_attendance(name):
    """Append timestamped attendance if not already present for today."""
    now = datetime.now()
    ts = now.isoformat(sep=' ', timespec='seconds')
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, 'w') as f:
            f.write('Name,Datetime\n')

    today = now.date()
    with open(ATTENDANCE_FILE, 'r+') as f:
        lines = f.readlines()
        for line in lines[1:]:
            parts = line.strip().split(',')
            if len(parts) < 2:
                continue
            existing_name, existing_ts = parts[0], parts[1]
            try:
                existing_date = datetime.fromisoformat(existing_ts).date()
            except Exception:
                continue
            if existing_name == name and existing_date == today:
                if VERBOSE:
                    print(f'Attendance already marked for {name} today.')
                return
        # append
        f.write(f'{name},{ts}\n')
        if VERBOSE:
            print(f'Attendance marked for {name} at {ts}.')


def read_last_run():
    if os.path.exists(LAST_RUN_FILE):
        try:
            with open(LAST_RUN_FILE, 'r') as f:
                return f.read().strip()
        except Exception:
            return None
    return None


def write_last_run():
    try:
        now = datetime.now().isoformat(sep=' ', timespec='seconds')
        with open(LAST_RUN_FILE, 'w') as f:
            f.write(now)
    except Exception:
        pass


def interactive_capture_and_train():
    """If no model exists, provide interactive capture and training loop."""
    print('No pre-trained LBPH model found. Starting interactive capture.')
    print("Instructions: 'c' = capture images for a name, 't' = train model, 'q' = quit")
    cascade = cv2.CascadeClassifier(HAAR_CASCADE)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open camera')
        return None, None

    name_counters = {}
    # initialize counters from existing files
    for fname in os.listdir(KNOWN_FACES_DIR):
        base = os.path.splitext(fname)[0]
        if '_' in base:
            nm = base.split('_')[0]
            try:
                idx = int(base.split('_')[-1])
            except Exception:
                idx = 0
            name_counters[nm] = max(name_counters.get(nm, 0), idx)

    recognizer, labels = None, None

    while True:
        ret, frame = cap.read()
        if not ret:
            print('Failed to read from camera')
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in rects:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, "Press c:capture t:train q:quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('Capture Mode', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            # capture flow
            cap.release()
            cv2.destroyAllWindows()
            name = input('Enter name to capture (single word): ').strip()
            if not name:
                print('Invalid name')
                cap = cv2.VideoCapture(0)
                continue
            os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
            counter = name_counters.get(name, 0)
            print("Capturing for:", name, "- press 's' to save a face, 'n' when done")
            cap2 = cv2.VideoCapture(0)
            if not cap2.isOpened():
                print('Cannot open camera for capture')
                cap = cv2.VideoCapture(0)
                continue
            while True:
                ret2, frame2 = cap2.read()
                if not ret2:
                    break
                gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
                rects2 = cascade.detectMultiScale(gray2, scaleFactor=1.1, minNeighbors=5)
                for (x, y, w, h) in rects2:
                    cv2.rectangle(frame2, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.imshow('Capture - press s to save, n to stop', frame2)
                k2 = cv2.waitKey(1) & 0xFF
                if k2 == ord('s'):
                    if len(rects2) == 0:
                        print('No face detected, not saved.')
                        continue
                    x, y, w, h = max(rects2, key=lambda r: r[2] * r[3])
                    face = gray2[y:y + h, x:x + w]
                    face_resized = cv2.resize(face, FACE_SIZE)
                    counter += 1
                    fname = os.path.join(KNOWN_FACES_DIR, f"{name}_{counter}.jpg")
                    cv2.imwrite(fname, face_resized)
                    print('Saved', fname)
                if k2 == ord('n'):
                    break
            cap2.release()
            cv2.destroyAllWindows()
            name_counters[name] = counter
            cap = cv2.VideoCapture(0)
        if key == ord('t'):
            recognizer, labels = train_and_save_lbph(KNOWN_FACES_DIR)
            if recognizer is not None:
                print('Training complete. Entering recognition mode.')
                cv2.destroyAllWindows()
                break

    cap.release()
    cv2.destroyAllWindows()
    return recognizer, labels


def main():
    try:
        recognizer, labels = load_lbph()
    except RuntimeError as e:
        print(e)
        write_last_run()
        return

    last_run = read_last_run()

    if recognizer is None:
        recognizer, labels = train_and_save_lbph(KNOWN_FACES_DIR)

    if recognizer is None:
        recognizer, labels = interactive_capture_and_train()
        if recognizer is None:
            print('No model trained. Exiting.')
            write_last_run()
            return

    # Prepare cascade for detection
    cascade = cv2.CascadeClassifier(HAAR_CASCADE)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open camera')
        write_last_run()
        return

    print('Press q to quit. Recognizer loaded with labels:', labels)

    current_recognized = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print('Failed to grab frame')
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in rects:
            face = gray[y:y + h, x:x + w]
            face_resized = cv2.resize(face, FACE_SIZE)
            try:
                label_id, confidence = recognizer.predict(face_resized)
            except Exception as ex:
                if VERBOSE:
                    print('Recognizer predict error:', ex)
                continue

            name = 'uday'
            if VERBOSE:
                print(f'Predict -> label: {label_id}, confidence: {confidence}')
            # LBPH: lower confidence = better match
            if confidence <= LBPH_THRESHOLD and labels and 0 <= label_id < len(labels):
                name = labels[label_id].upper()
                mark_attendance(name)

            # draw box and name
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f'{name} ({int(confidence)})', (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # also draw name below the face box with a filled background for readability
            try:
                text = uday
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.9
                thickness = 2
                (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
                tx = x + max(0, (w - text_w) // 2)
                ty = y + h + text_h + 10
                cv2.rectangle(frame, (tx - 6, ty - text_h - 6), (tx + text_w + 6, ty + 6), (0, 0, 0), cv2.FILLED)
                cv2.putText(frame, text, (tx, ty), font, font_scale, (255, 255, 255), thickness)
            except Exception:
                pass

            if name != 'uday':
                current_recognized = name

        # show last run at top-left
        last_text = f'Last run: {last_run}' if last_run else 'Last run: never'
        cv2.putText(frame, last_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        # draw bottom bar with currently recognized name
        h_frame, w_frame = frame.shape[0], frame.shape[1]
        cv2.rectangle(frame, (0, h_frame - 40), (w_frame, h_frame), (30, 30, 30), cv2.FILLED)
        display_name = current_recognized if current_recognized else 'None'
        cv2.putText(frame, f'Recognized: {display_name}', (10, h_frame - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow('LBPH Attendance', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    write_last_run()


if __name__ == '__main__':
    main()
