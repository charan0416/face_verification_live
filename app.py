import os
import cv2
import numpy as np
import face_recognition
import base64
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# --- CONFIGURATION ---
DATABASE_FOLDER = 'database'
VERIFICATION_THRESHOLD = 0.50  # Lower = Stricter

# --- GLOBAL VARIABLES TO STORE DATABASE ---
known_face_encodings = []
known_face_names = []

def load_database():
    """Loads all images from folder into memory on startup"""
    print("📂 Loading Database... (Please wait)")
    
    if not os.path.exists(DATABASE_FOLDER):
        os.makedirs(DATABASE_FOLDER)
        print(f"❌ '{DATABASE_FOLDER}' folder created. Please add images and restart.")
        return

    files = os.listdir(DATABASE_FOLDER)
    count = 0
    
    for filename in files:
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(DATABASE_FOLDER, filename)
            try:
                # Load image
                img = face_recognition.load_image_file(path)
                # Encode face
                encodings = face_recognition.face_encodings(img)
                
                if len(encodings) > 0:
                    known_face_encodings.append(encodings[0])
                    # Clean filename: "elon_musk.jpg" -> "Elon Musk"
                    name = os.path.splitext(filename)[0].replace("_", " ").title()
                    known_face_names.append(name)
                    count += 1
            except Exception as e:
                print(f"⚠️ Skipped {filename}: {e}")
                
    print(f"✅ Database Loaded: {count} people recognized.")

# Load database immediately when app starts
load_database()

def base64_to_cv2(base64_string):
    if "base64," in base64_string:
        base64_string = base64_string.split(",")[1]
    img_data = base64.b64decode(base64_string)
    nparr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/verify', methods=['POST'])
def verify():
    if not known_face_encodings:
        return jsonify({"success": False, "message": "Database is empty!"}), 500

    data = request.json
    captured_b64 = data.get('image')
    
    # 1. Decode Image
    captured_img = base64_to_cv2(captured_b64)
    rgb_captured = cv2.cvtColor(captured_img, cv2.COLOR_BGR2RGB)
    
    # 2. Find Face in captured photo
    face_locations = face_recognition.face_locations(rgb_captured)
    face_encodings = face_recognition.face_encodings(rgb_captured, face_locations)

    if len(face_encodings) == 0:
        return jsonify({"success": False, "message": "No face detected in photo."}), 200

    # 3. Compare captured face vs ALL database faces
    unknown_encoding = face_encodings[0]
    
    # Calculate distance to every single image in database
    face_distances = face_recognition.face_distance(known_face_encodings, unknown_encoding)
    
    # Find the index of the smallest distance (best match)
    best_match_index = np.argmin(face_distances)
    best_match_score = face_distances[best_match_index]

    # 4. Verification Logic
    if best_match_score < VERIFICATION_THRESHOLD:
        name = known_face_names[best_match_index]
        return jsonify({
            "success": True, 
            "message": f"Hi {name} 👋", 
            "score": round((1 - best_match_score) * 100, 1)
        })
    else:
        return jsonify({
            "success": False, 
            "message": "Unknown Person",
            "score": round((1 - best_match_score) * 100, 1)
        })

if __name__ == '__main__':
    app.run(debug=True, port=5000)