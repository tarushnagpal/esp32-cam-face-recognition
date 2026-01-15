"""
ESP32-CAM Face Recognition Server

Consumes MJPEG stream from ESP32-CAM, performs real-time face detection,
recognition, and tracking. Stores face images organized by person with
automatic duplicate detection using face embeddings.

Features:
- Real-time MJPEG stream processing
- Face detection and recognition using face_recognition library
- Automatic person identification and tracking
- Detection timeline with 30-second bucketing
- Web dashboard with graphs and statistics
- Person merging for duplicate consolidation
"""

from flask import Flask, request, send_file, render_template, jsonify, Response
import os
from datetime import datetime, timedelta
import glob
import cv2
import numpy as np
import face_recognition
import pickle
import json
import threading
import time
from collections import defaultdict
import requests
import shutil

app = Flask(__name__)

# Configuration
DATA_FOLDER = 'entrance_monitoring'
ENCODINGS_FILE = 'face_encodings.pkl'
DETECTIONS_FILE = 'detections.json'
FULL_IMAGES_FOLDER = os.path.join(DATA_FOLDER, 'full_images')
FACES_FOLDER = os.path.join(DATA_FOLDER, 'faces')
TEMPLATES_FOLDER = 'templates'
MAX_FILES_PER_PERSON = 50
MAX_FULL_IMAGES = 100
TOLERANCE = 0.5
MIN_FACE_SIZE = 50
MAX_ENCODINGS_PER_PERSON = 20
MODEL = 'hog'
BACKUP_INTERVAL = 60  # Backup every 60 seconds
BUCKET_SIZE = 30  # 30 seconds per bucket

# ESP32-CAM stream URL - Update with your ESP32-CAM IP address
ESP32_STREAM_URL = "http://ESP-32-IP:81/stream"

# Create folders if they don't exist
for folder in [DATA_FOLDER, FULL_IMAGES_FOLDER, FACES_FOLDER, TEMPLATES_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Detection tracking: {person_id: [timestamp1, timestamp2, ...]}
person_detections = {}
backup_lock = threading.Lock()
stream_active = False
mjpeg_thread = None

def load_encodings():
    """Load face encodings from file"""
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'rb') as f:
            return pickle.load(f)
    return {}

def save_encodings(encodings):
    """Save face encodings to file"""
    with open(ENCODINGS_FILE, 'wb') as f:
        pickle.dump(encodings, f)

def load_detections():
    """Load detection history from file"""
    if os.path.exists(DETECTIONS_FILE):
        with open(DETECTIONS_FILE, 'r') as f:
            data = json.load(f)
            # Convert ISO strings back to datetime
            result = {}
            for person_id, timestamps in data.items():
                result[person_id] = [datetime.fromisoformat(ts) for ts in timestamps]
            return result
    return {}

def save_detections():
    """Save detection history to file"""
    with backup_lock:
        data = {}
        for person_id, timestamps in person_detections.items():
            # Convert datetime to ISO string
            data[person_id] = [ts.isoformat() for ts in timestamps]
        
        with open(DETECTIONS_FILE, 'w') as f:
            json.dump(data, f, indent=2)

def backup_thread():
    """Background thread to backup detections every minute"""
    while True:
        time.sleep(BACKUP_INTERVAL)
        save_detections()
        print(f"Backup completed at {datetime.now().strftime('%H:%M:%S')}")

def mjpeg_consumer_thread():
    """Background thread to consume MJPEG stream from ESP32-CAM"""
    global stream_active
    
    print(f"Starting MJPEG consumer thread for {ESP32_STREAM_URL}")
    
    while stream_active:
        try:
            # Connect to MJPEG stream
            response = requests.get(ESP32_STREAM_URL, stream=True, timeout=10)
            
            if response.status_code != 200:
                print(f"Failed to connect to stream: {response.status_code}")
                time.sleep(5)
                continue
            
            print("Connected to MJPEG stream - Processing frames as fast as possible")
            
            bytes_data = bytes()
            frame_count = 0
            start_time = time.time()
            
            for chunk in response.iter_content(chunk_size=1024):
                if not stream_active:
                    break
                
                bytes_data += chunk
                
                # Find JPEG boundaries
                a = bytes_data.find(b'\xff\xd8')  # JPEG start
                b = bytes_data.find(b'\xff\xd9')  # JPEG end
                
                if a != -1 and b != -1:
                    jpg = bytes_data[a:b+2]
                    bytes_data = bytes_data[b+2:]
                    
                    # Process every frame immediately
                    process_frame(jpg)
                    
                    frame_count += 1
                    
                    # Print FPS stats every 10 seconds
                    elapsed = time.time() - start_time
                    if elapsed >= 10:
                        fps = frame_count / elapsed
                        print(f"Processing rate: {fps:.2f} FPS ({frame_count} frames in {elapsed:.1f}s)")
                        frame_count = 0
                        start_time = time.time()
                        
        except requests.exceptions.RequestException as e:
            print(f"Stream connection error: {e}")
            time.sleep(5)
        except Exception as e:
            print(f"Error in MJPEG consumer: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(5)
    
    print("MJPEG consumer thread stopped")

def process_frame(jpg_bytes):
    """Process a single JPEG frame from the stream"""
    try:
        # Decode JPEG
        nparr = np.frombuffer(jpg_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return
        
        timestamp = datetime.now()
        
        # Detect faces
        face_locations, face_encodings = detect_and_encode_faces(image)
        
        if len(face_encodings) == 0:
            return
        
        print(f"[{timestamp.strftime('%H:%M:%S')}] Detected {len(face_encodings)} face(s)")
        
        # Generate full image filename
        full_image_filename = f'{timestamp.strftime("%Y%m%d_%H%M%S_%f")}.jpg'
        full_image_path = os.path.join(FULL_IMAGES_FOLDER, full_image_filename)
        
        detected_persons = []
        
        for idx, (location, encoding) in enumerate(zip(face_locations, face_encodings)):
            # Find matching person
            person_id, confidence = find_matching_person(encoding)
            
            if person_id is None:
                # New person
                new_id = get_next_person_id()
                person_id = f'person_{new_id}'
                person_folder = os.path.join(FACES_FOLDER, person_id)
                os.makedirs(person_folder, exist_ok=True)
                known_face_encodings[person_id] = [encoding]
                print(f"New person detected: {person_id}")
            else:
                person_folder = os.path.join(FACES_FOLDER, person_id)
                os.makedirs(person_folder, exist_ok=True)
                add_encoding_smart(person_id, encoding)
            
            # Record detection
            add_detection(person_id, timestamp)
            
            # Save face crop
            top, right, bottom, left = location
            padding = 20
            top = max(0, top - padding)
            left = max(0, left - padding)
            bottom = min(image.shape[0], bottom + padding)
            right = min(image.shape[1], right + padding)
            
            face_image = image[top:bottom, left:right]
            cleanup_old_files(person_folder, MAX_FILES_PER_PERSON)
            
            face_filename = f'{timestamp.strftime("%Y%m%d_%H%M%S_%f")}_face{idx}.jpg'
            face_path = os.path.join(person_folder, face_filename)
            cv2.imwrite(face_path, face_image)
            
            detected_persons.append(person_id)
        
        # Save full image if faces detected
        if detected_persons:
            cleanup_old_files(FULL_IMAGES_FOLDER, MAX_FULL_IMAGES)
            cv2.imwrite(full_image_path, image)
        
        save_encodings(known_face_encodings)
        print(f"Processed: {', '.join(detected_persons)}")
        
    except Exception as e:
        print(f"Error processing frame: {e}")
        import traceback
        traceback.print_exc()

known_face_encodings = load_encodings()
person_detections = load_detections()

backup_daemon = threading.Thread(target=backup_thread, daemon=True)
backup_daemon.start()

stream_active = True
mjpeg_thread = threading.Thread(target=mjpeg_consumer_thread, daemon=True)
mjpeg_thread.start()

def get_next_person_id():
    """Generate next person ID"""
    person_folders = glob.glob(os.path.join(FACES_FOLDER, 'person_*'))
    if not person_folders:
        return 1
    
    ids = []
    for folder in person_folders:
        try:
            person_id = int(os.path.basename(folder).split('_')[1])
            ids.append(person_id)
        except:
            continue
    
    return max(ids) + 1 if ids else 1

def is_face_large_enough(face_location):
    """Check if face is large enough to be reliable"""
    top, right, bottom, left = face_location
    width = right - left
    height = bottom - top
    return width >= MIN_FACE_SIZE and height >= MIN_FACE_SIZE

def detect_and_encode_faces(image):
    """Detect faces and return their encodings with locations"""
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_image, model=MODEL)
    valid_locations = [loc for loc in face_locations if is_face_large_enough(loc)]
    
    if not valid_locations:
        return [], []
    
    face_encodings = face_recognition.face_encodings(rgb_image, valid_locations, num_jitters=2)
    return valid_locations, face_encodings

def find_matching_person(face_encoding):
    """Find if the face matches any known person"""
    if not known_face_encodings:
        return None, 0.0
    
    best_person = None
    best_confidence = 1.0
    
    for person_id, encodings in known_face_encodings.items():
        matches = face_recognition.compare_faces(encodings, face_encoding, tolerance=TOLERANCE)
        
        if True in matches:
            face_distances = face_recognition.face_distance(encodings, face_encoding)
            min_distance = np.min(face_distances)
            match_count = sum(matches)
            match_ratio = match_count / len(encodings)
            confidence_score = (0.7 * min_distance) + (0.3 * (1 - match_ratio))
            
            if confidence_score < best_confidence:
                best_confidence = confidence_score
                best_person = person_id
    
    if best_person and best_confidence < 0.4:
        return best_person, best_confidence
    
    return None, best_confidence

def add_encoding_smart(person_id, new_encoding):
    """Add encoding to person, maintaining diversity"""
    if person_id not in known_face_encodings:
        known_face_encodings[person_id] = []
    
    encodings = known_face_encodings[person_id]
    
    if len(encodings) < 5:
        encodings.append(new_encoding)
        return True
    
    distances = face_recognition.face_distance(encodings, new_encoding)
    avg_distance = np.mean(distances)
    
    if avg_distance > 0.3 and len(encodings) < MAX_ENCODINGS_PER_PERSON:
        encodings.append(new_encoding)
        return True
    
    if len(encodings) >= MAX_ENCODINGS_PER_PERSON:
        max_dist_idx = np.argmax(distances)
        if distances[max_dist_idx] > 0.4:
            encodings[max_dist_idx] = new_encoding
            return True
    
    return False

def add_detection(person_id, timestamp):
    """Add a detection timestamp for a person"""
    if person_id not in person_detections:
        person_detections[person_id] = []
    
    person_detections[person_id].append(timestamp)
    
    # Keep only last 7 days of detections
    cutoff = datetime.now() - timedelta(days=7)
    person_detections[person_id] = [
        ts for ts in person_detections[person_id] if ts > cutoff
    ]

def get_bucketed_detections(person_id, hours=24):
    """Get detection counts bucketed by BUCKET_SIZE seconds"""
    if person_id not in person_detections:
        return []
    
    cutoff = datetime.now() - timedelta(hours=hours)
    recent_detections = [ts for ts in person_detections[person_id] if ts > cutoff]
    
    if not recent_detections:
        return []
    
    # Create buckets
    buckets = defaultdict(int)
    
    for ts in recent_detections:
        # Round down to nearest bucket
        bucket_time = ts.replace(second=(ts.second // BUCKET_SIZE) * BUCKET_SIZE, microsecond=0)
        buckets[bucket_time] += 1
    
    # Convert to sorted list
    result = [{'time': k.isoformat(), 'count': v} for k, v in sorted(buckets.items())]
    return result

def cleanup_old_files(folder, max_files):
    """Keep only the most recent files in a folder"""
    files = glob.glob(os.path.join(folder, '*.jpg'))
    
    if len(files) >= max_files:
        files.sort(key=os.path.getmtime)
        files_to_delete = len(files) - max_files + 1
        
        for i in range(files_to_delete):
            try:
                os.remove(files[i])
            except Exception as e:
                print(f"Error deleting file: {e}")

@app.route('/stream/status')
def stream_status():
    """Get stream connection status"""
    return jsonify({
        'active': stream_active,
        'url': ESP32_STREAM_URL
    })

@app.route('/stream/reconnect', methods=['POST'])
def stream_reconnect():
    """Reconnect to stream"""
    global stream_active, mjpeg_thread
    
    stream_active = False
    time.sleep(2)
    
    stream_active = True
    mjpeg_thread = threading.Thread(target=mjpeg_consumer_thread, daemon=True)
    mjpeg_thread.start()
    
    return "Stream reconnecting", 200

@app.route('/upload', methods=['POST'])
def upload_image():
    try:
        image_data = request.data
        
        if not image_data:
            return "No image data received", 400
        
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return "Invalid image data", 400
        
        timestamp = datetime.now()
        
        # Detect faces first
        print("Detecting faces...")
        face_locations, face_encodings = detect_and_encode_faces(image)
        
        if len(face_encodings) == 0:
            print("No valid faces detected")
            return "No face detected", 200
        
        print(f"Detected {len(face_encodings)} face(s)")
        
        # Generate full image filename (save later only if faces detected)
        full_image_filename = f'{timestamp.strftime("%Y%m%d_%H%M%S_%f")}.jpg'
        full_image_path = os.path.join(FULL_IMAGES_FOLDER, full_image_filename)
        
        # Process each face
        detected_persons = []
        persons_in_frame = []
        
        for idx, (location, encoding) in enumerate(zip(face_locations, face_encodings)):
            # Find matching person
            person_id, confidence = find_matching_person(encoding)
            
            if person_id is None:
                # New person
                new_id = get_next_person_id()
                person_id = f'person_{new_id}'
                person_folder = os.path.join(FACES_FOLDER, person_id)
                os.makedirs(person_folder, exist_ok=True)
                known_face_encodings[person_id] = [encoding]
                print(f"New person detected: {person_id}, created folder: {person_folder}")
            else:
                person_folder = os.path.join(FACES_FOLDER, person_id)
                # Make sure folder exists
                os.makedirs(person_folder, exist_ok=True)
                print(f"Matched to {person_id} (confidence: {confidence:.3f})")
                add_encoding_smart(person_id, encoding)
            
            # Record detection
            add_detection(person_id, timestamp)
            persons_in_frame.append(person_id)
            
            # Save face crop
            top, right, bottom, left = location
            padding = 20
            top = max(0, top - padding)
            left = max(0, left - padding)
            bottom = min(image.shape[0], bottom + padding)
            right = min(image.shape[1], right + padding)
            
            face_image = image[top:bottom, left:right]
            
            # Cleanup old files for this person
            cleanup_old_files(person_folder, MAX_FILES_PER_PERSON)
            
            # Save face image
            face_filename = f'{timestamp.strftime("%Y%m%d_%H%M%S_%f")}_face{idx}.jpg'
            face_path = os.path.join(person_folder, face_filename)
            
            success = cv2.imwrite(face_path, face_image)
            if success:
                print(f"Saved face image: {face_path}")
            else:
                print(f"ERROR: Failed to save face image: {face_path}")
            
            detected_persons.append(person_id)
            print(f"Recorded detection: {person_id} at {timestamp.strftime('%H:%M:%S')}")
        
        # Only save full image if faces were detected
        if detected_persons:
            cleanup_old_files(FULL_IMAGES_FOLDER, MAX_FULL_IMAGES)
            cv2.imwrite(full_image_path, image)
            print(f"Saved full image: {full_image_path}")
        else:
            # Remove the full image we created earlier since no faces detected
            if os.path.exists(full_image_path):
                os.remove(full_image_path)
        
        save_encodings(known_face_encodings)
        
        return f"Processed {len(face_encodings)} face(s): {', '.join(detected_persons)}", 200
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return f"Error: {str(e)}", 500

@app.route('/')
def index():
    """Main dashboard route"""
    person_folders = glob.glob(os.path.join(FACES_FOLDER, 'person_*'))
    
    persons_data = []
    for folder in sorted(person_folders):
        person_id = os.path.basename(folder)
        image_files = sorted(glob.glob(os.path.join(folder, '*.jpg')), key=os.path.getmtime, reverse=True)
        latest_images = image_files[:5]
        
        total_detections = len(person_detections.get(person_id, []))
        last_seen = None
        if person_id in person_detections and person_detections[person_id]:
            last_seen = max(person_detections[person_id])
        
        images_data = []
        for img_path in latest_images:
            img_name = os.path.basename(img_path)
            try:
                timestamp_str = img_name.split('_face')[0]
                img_time = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S_%f')
                time_display = img_time.strftime('%H:%M:%S')
            except:
                time_display = "Unknown"
            
            images_data.append({
                'filename': img_name,
                'time': time_display
            })
        
        persons_data.append({
            'id': person_id,
            'total_images': len(image_files),
            'total_detections': total_detections,
            'encodings': len(known_face_encodings.get(person_id, [])),
            'last_seen': last_seen,
            'images': images_data
        })
    
    total_full_images = len(glob.glob(os.path.join(FULL_IMAGES_FOLDER, '*.jpg')))
    
    return render_template('index.html', 
                         persons=persons_data,
                         total_persons=len(persons_data),
                         total_images=total_full_images,
                         model=MODEL,
                         tolerance=TOLERANCE,
                         now=datetime.now())

@app.route('/api/persons')
def get_all_persons():
    """Get list of all persons for selection"""
    person_folders = glob.glob(os.path.join(FACES_FOLDER, 'person_*'))
    persons = []
    
    for folder in sorted(person_folders):
        person_id = os.path.basename(folder)
        image_count = len(glob.glob(os.path.join(folder, '*.jpg')))
        detection_count = len(person_detections.get(person_id, []))
        
        # Get a sample image
        images = sorted(glob.glob(os.path.join(folder, '*.jpg')), key=os.path.getmtime, reverse=True)
        sample_image = os.path.basename(images[0]) if images else None
        
        persons.append({
            'id': person_id,
            'image_count': image_count,
            'detection_count': detection_count,
            'sample_image': sample_image
        })
    
    return jsonify(persons)

@app.route('/api/merge', methods=['POST'])
def merge_persons():
    """
    Merge two persons into one. Combines images, encodings, and detection history.
    
    Request body:
    {
        "source_id": "person_1",  # Person to merge FROM (will be deleted)
        "target_id": "person_2"   # Person to merge INTO (will keep data)
    }
    """
    try:
        data = request.json
        source_id = data.get('source_id')
        target_id = data.get('target_id')
        
        if not source_id or not target_id:
            return jsonify({'error': 'Both source_id and target_id required'}), 400
        
        if source_id == target_id:
            return jsonify({'error': 'Cannot merge person with itself'}), 400
        
        source_folder = os.path.join(FACES_FOLDER, source_id)
        target_folder = os.path.join(FACES_FOLDER, target_id)
        
        if not os.path.exists(source_folder):
            return jsonify({'error': f'{source_id} not found'}), 404
        
        if not os.path.exists(target_folder):
            return jsonify({'error': f'{target_id} not found'}), 404
        
        source_images = glob.glob(os.path.join(source_folder, '*.jpg'))
        moved_count = 0
        
        for img_path in source_images:
            img_name = os.path.basename(img_path)
            target_path = os.path.join(target_folder, img_name)
            
            if os.path.exists(target_path):
                base, ext = os.path.splitext(img_name)
                counter = 1
                while os.path.exists(target_path):
                    img_name = f"{base}_merged{counter}{ext}"
                    target_path = os.path.join(target_folder, img_name)
                    counter += 1
            
            shutil.move(img_path, target_path)
            moved_count += 1
        
        if source_id in known_face_encodings:
            source_encodings = known_face_encodings[source_id]
            
            if target_id not in known_face_encodings:
                known_face_encodings[target_id] = []
            
            for encoding in source_encodings:
                if len(known_face_encodings[target_id]) < MAX_ENCODINGS_PER_PERSON:
                    known_face_encodings[target_id].append(encoding)
                else:
                    distances = face_recognition.face_distance(
                        known_face_encodings[target_id], 
                        encoding
                    )
                    max_dist_idx = np.argmax(distances)
                    if distances[max_dist_idx] > 0.4:
                        known_face_encodings[target_id][max_dist_idx] = encoding
            
            del known_face_encodings[source_id]
        
        if source_id in person_detections:
            if target_id not in person_detections:
                person_detections[target_id] = []
            
            person_detections[target_id].extend(person_detections[source_id])
            person_detections[target_id].sort()
            
            del person_detections[source_id]
        
        shutil.rmtree(source_folder)
        
        save_encodings(known_face_encodings)
        save_detections()
        
        return jsonify({
            'success': True,
            'message': f'Successfully merged {source_id} into {target_id}',
            'moved_images': moved_count,
            'total_encodings': len(known_face_encodings[target_id]),
            'total_detections': len(person_detections.get(target_id, []))
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detections/<person_id>')
def get_person_detections(person_id):
    """Get detection data for a person"""
    hours = request.args.get('hours', default=24, type=int)
    data = get_bucketed_detections(person_id, hours)
    return jsonify(data)

@app.route('/image/<person_id>/<filename>')
def serve_image(person_id, filename):
    """Serve face images"""
    try:
        image_path = os.path.join(FACES_FOLDER, person_id, filename)
        if os.path.exists(image_path):
            return send_file(image_path, mimetype='image/jpeg')
        return "Image not found", 404
    except Exception as e:
        return str(e), 500

@app.route('/reset', methods=['POST'])
def reset():
    """Reset all data"""
    import shutil
    
    if os.path.exists(DATA_FOLDER):
        shutil.rmtree(DATA_FOLDER)
    
    for folder in [DATA_FOLDER, FULL_IMAGES_FOLDER, FACES_FOLDER]:
        os.makedirs(folder, exist_ok=True)
    
    global known_face_encodings, person_detections
    known_face_encodings = {}
    person_detections = {}
    save_encodings(known_face_encodings)
    save_detections()
    
    return "All data reset", 200

if __name__ == '__main__':
    print("=" * 60)
    print("🏠 ESP32-CAM Face Recognition System")
    print("=" * 60)
    print(f"Stream URL: {ESP32_STREAM_URL}")
    print(f"Data folder: {os.path.abspath(DATA_FOLDER)}")
    print(f"Model: {MODEL} | Tolerance: {TOLERANCE}")
    print(f"Known persons: {len(known_face_encodings)}")
    print("=" * 60)
    print("Web dashboard: http://localhost:8000")
    print("=" * 60)
    
    try:
        app.run(host='0.0.0.0', port=8000, debug=False, threaded=True)
    finally:
        stream_active = False