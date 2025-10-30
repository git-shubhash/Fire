from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from pymongo import MongoClient
import cv2
import base64
import threading
import time
import uuid
import datetime
import os
import json
from ultralytics import YOLO
from geopy.geocoders import Nominatim
from bson.objectid import ObjectId
import time
from twilio.rest import Client
import time
from pymongo import ASCENDING
from dotenv import load_dotenv
from groq import Groq
import logging
import serial

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Initialize Groq client
groq_client = None
try:
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        logger.error("GROQ_API_KEY not found in environment variables!")
    else:
        logger.info("GROQ_API_KEY found")
        groq_client = Groq(api_key=groq_api_key)
        logger.info("Groq client initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Groq client: {str(e)}")

app = Flask(__name__)
CORS(app, resources={
    r"/*": {
        "origins": ["http://localhost:5173", "http://localhost:3000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization", "Accept"],
        "supports_credentials": True
    }
})

# Custom JSON encoder to handle ObjectId
class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        if isinstance(obj, datetime.datetime):
            return obj.isoformat()
        return super().default(obj)

app.json_encoder = CustomJSONEncoder

# Twilio Configuration from environment variables
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")
EMERGENCY_CONTACT = os.getenv("EMERGENCY_CONTACT")

# Initialize Twilio client only if credentials are available
twilio_client = None
if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
    twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    print("Twilio client initialized successfully")
else:
    print("Warning: Twilio credentials not found in environment variables")

last_alert_time = {}
ALERT_COOLDOWN = 300 

ALERT_TRIGGERS = ["weapon", "Gun", "Knife", "Pistol", "Fire", "Accident", "smoking"]

def send_alert(detection_type, location, camera_name):
    """Send SMS and call alert for critical detections"""
    current_time = time.time()
    alert_key = f"{detection_type}_{camera_name}"
    
    # Check if we've sent an alert for this type recently
    if alert_key in last_alert_time and current_time - last_alert_time[alert_key] < ALERT_COOLDOWN:
        print(f"Skipping alert for {alert_key} - within cooldown period")
        return
    
    # Update last alert time
    last_alert_time[alert_key] = current_time
    
    # Create alert message
    message = f"ALERT: {detection_type} detected on {camera_name} at {location}. Please check the system immediately."
    
    # Check if Twilio client is available
    if not twilio_client:
        print("Warning: Twilio client not initialized. Alert not sent.")
        return
    
    try:
        # Send SMS
        sms = twilio_client.messages.create(
            body=message,
            from_=TWILIO_PHONE_NUMBER,
            to=EMERGENCY_CONTACT
        )
        print(f"SMS alert sent: {sms.sid}")
        
        # Make call with TwiML
        twiml = f"""
        <Response>
            <Say>Emergency Alert! {detection_type} detected on {camera_name} at {location}. Please check the system immediately.</Say>
            <Pause length="1"/>
            <Say>I repeat. {detection_type} detected on {camera_name}. This is an automated alert.</Say>
        </Response>
        """
        
        call = twilio_client.calls.create(
            twiml=twiml,
            from_=TWILIO_PHONE_NUMBER,
            to=EMERGENCY_CONTACT
        )
        print(f"Call alert initiated: {call.sid}")
        
    except Exception as e:
        print(f"Error sending Twilio alert: {e}")

# Create a custom JSON provider for SocketIO
class SocketIOCustomJSONProvider:
    @staticmethod
    def dumps(obj, **kwargs):
        return json.dumps(obj, cls=CustomJSONEncoder, **kwargs)
    
    @staticmethod
    def loads(string, **kwargs):
        return json.loads(string, **kwargs)

# Initialize SocketIO with custom JSON provider
socketio = SocketIO(app, cors_allowed_origins="*", json=SocketIOCustomJSONProvider)

# Initialize models dictionary and create models folder
models = {}
models_folder = os.path.join(os.path.dirname(__file__), 'models')
if not os.path.exists(models_folder):
    os.makedirs(models_folder)

active_streams = {}
active_cameras = {}
active_serial_connections = {}
last_detection_time = {}
geolocator = Nominatim(user_agent="vision_x_app")

# MongoDB connection
try:
    mongodb_uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
    mongodb_database = os.getenv("MONGODB_DATABASE", "pp2")
    
    client = MongoClient(mongodb_uri)
    db = client[mongodb_database]
    detections_collection = db['detections']
    cameras_collection = db['cameras']
    print("Connected to MongoDB")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")

def load_model(model_name):
    """Load YOLO model - always use best.pt for all detections."""
    global models  # Ensure models is a global dictionary
    if 'models' not in globals():
        models = {}

    # Always use best.pt for all detections
    if 'best' not in models:
        models['best'] = YOLO("best.pt")
        print("Loaded best.pt model for all detections")

    return models['best']


def get_location_name(lat, lon):
    try:
        location = geolocator.reverse((lat, lon))
        if location:
            address = location.raw.get('address', {})
            # Try to get city name directly
            city = address.get('city')
            if city:
                return city
            # If no city is found, try fall back to town or village
            town = address.get('town')
            if town:
                return town
            village = address.get('village')
            if village:
                return village
            # Last resort - return the coordinates
            return f"{lat}, {lon}"
        return f"{lat}, {lon}"
    except Exception as e:
        print(f"Error getting location: {e}")
        return f"{lat}, {lon}"

def connect_serial(com_port):
    """Connect to ESP32 via serial port"""
    try:
        ser = serial.Serial(com_port, 115200, timeout=0.5)  # Reduced timeout
        time.sleep(0.5)  # Reduced wait time
        print(f"✅ Connected to ESP32 on {com_port}")
        return ser
    except Exception as e:
        print(f"❌ Could not connect to ESP32 on {com_port}: {e}")
        return None

def read_sensors(ser):
    """Reads JSON data from ESP32 serial."""
    if ser:
        try:
            if ser.in_waiting > 0:
                line = ser.readline().decode().strip()
                print(f"Raw serial data: {line}")  # Debug print
                if line.startswith("{") and line.endswith("}"):
                    sensor_data = json.loads(line)
                    print(f"Parsed sensor data: {sensor_data}")  # Debug print
                    return sensor_data
        except Exception as e:
            print(f"⚠️ JSON parse error: {e}")
            print(f"Raw line that failed: {line if 'line' in locals() else 'No line'}")
    else:
        print("⚠️ Serial connection is None")
    return None

def send_alert_to_esp32(ser, state):
    """Sends buzzer trigger commands to ESP32."""
    if ser:
        try:
            if state.lower() == "on":
                ser.write(b'ALERT_ON\n')
                print(f"🔊 Buzzer turned ON")
            elif state.lower() == "off":
                ser.write(b'ALERT_OFF\n')
                print(f"🔇 Buzzer turned OFF")
        except Exception as e:
            print(f"Error sending alert to ESP32: {e}")

def manual_buzzer_control(camera_id, state):
    """Manual buzzer control for specific camera"""
    if camera_id in active_serial_connections:
        ser = active_serial_connections[camera_id]
        send_alert_to_esp32(ser, state)
        return True
    return False

def release_camera(camera_id):
    """Release camera and serial resources"""
    if camera_id in active_cameras:
        cap = active_cameras[camera_id]
        cap.release()
        del active_cameras[camera_id]
    if camera_id in active_serial_connections:
        ser = active_serial_connections[camera_id]
        if ser:
            ser.close()
        del active_serial_connections[camera_id]
    if camera_id in active_streams:
        del active_streams[camera_id]




# Dictionary to track last detection time for each camera



# Ensure an index for optimized duplicate checking
detections_collection.create_index([("camera_id", ASCENDING), ("label", ASCENDING), ("detection_time", ASCENDING)])

def generate_frames(camera_id, camera_index, model_name, com_port):
    try:
        camera_info = cameras_collection.find_one({"_id": ObjectId(camera_id) if isinstance(camera_id, str) and len(camera_id) == 24 else camera_id})
        camera_name = f"Camera {camera_index + 1}"
        camera_location = camera_info.get("location", {}) if camera_info else {}

        allowed_classes = ["person", "with_mask", "without_mask", "cigarette", "Fire", "Gun", "Knife", "Pistol",  "fire", "Accident","smoking"]
        lat = camera_location.get("lat", 13.073578) 
        lon = camera_location.get("lon", 77.499902) 
        location_name = get_location_name(lat, lon) if lat and lon else "Default Location"

        # Setup camera
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        active_cameras[camera_id] = cap

        # Setup serial connection for sensors
        ser = connect_serial(com_port)
        active_serial_connections[camera_id] = ser
        
        # Test mode - if no ESP32 connected, simulate sensor data
        test_mode = ser is None
        if test_mode:
            print(f"⚠️ No ESP32 connected on {com_port}, running in test mode with simulated sensor data")

        model = load_model('best')  # Always use best.pt model

        detection_images_dir = os.path.join(os.path.dirname(__file__), 'static', 'detection_images')
        if not os.path.exists(detection_images_dir):
            os.makedirs(detection_images_dir)

        # Initialize sensor data with fallback values
        temp, gas, flame = 25.0, 0, 1  # Default safe values
        alert_active = False
        sensor_connection_status = "Connecting..."
        frame_count = 0

        print(f"Starting camera stream for {camera_name} on {com_port}")

        while camera_id in active_streams:
            success, frame = cap.read()
            if not success:
                break

            # ---- Step 1: YOLO Fire Detection ----
            fire_detected = False
            results = model(frame)

            detections = []
            now = time.strftime("%H:%M")  # Only hours and minutes, ignore seconds
            detection_date = time.strftime("%Y-%m-%d")

            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = model.names[int(box.cls[0])]
                    conf = float(box.conf[0])

                    if label in allowed_classes and conf > 0.2:
                        # Check for fire detection
                        if label.lower() == "fire" or "smoke":
                            fire_detected = True
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(frame, f"FIRE {conf*100:.1f}%", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        else:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                        # Check if a similar detection already exists in the same minute
                        existing_detection = detections_collection.find_one({
                            "camera_id": camera_id,
                            "label": label,
                            "detection_time": now,  # Only HH:MM format
                            "detection_date": detection_date
                        })

                        if existing_detection:
                            continue

                        detection_id = str(uuid.uuid4())
                        image_filename = f"{detection_id}.jpg"
                        image_path = os.path.join(detection_images_dir, image_filename)

                        padding = 50
                        y1_padded = max(0, y1 - padding)
                        y2_padded = min(frame.shape[0], y2 + padding)
                        x1_padded = max(0, x1 - padding)
                        x2_padded = min(frame.shape[1], x2 + padding)

                        detection_img = frame[y1_padded:y2_padded, x1_padded:x2_padded].copy()

                        image_url = None
                        if detection_img.size > 0:
                            cv2.imwrite(image_path, detection_img)
                            image_url = f"/static/detection_images/{image_filename}"

                        detection = {
                            "camera_id": camera_id,
                            "camera_name": camera_name,
                            "location": location_name,
                            "detection_time": now,  # HH:MM only
                            "detection_date": detection_date,
                            "model_used": "best",  # Always use best.pt model
                            "label": label,
                            "confidence": conf,
                            "bbox": [x1, y1, x2, y2],
                            "image_url": image_url
                        }
                        
                        result = detections_collection.insert_one(detection)
                        # Send alert via Twilio
                        send_alert(label, location_name, camera_name)

                        socket_detection = detection.copy()
                        socket_detection["_id"] = str(result.inserted_id)
                        detections.append(socket_detection)

            # ---- Step 2: Read IoT Sensor Data ----
            frame_count += 1
            sensors = read_sensors(ser)
            sensor_alert = False

            # Update sensor connection status based on frame count
            if frame_count < 10:
                sensor_connection_status = "Connecting..."
            elif test_mode:
                # Simulate sensor data for testing
                import random
                temp = 25.0 + random.uniform(-5, 10)  # Random temp between 20-35°C
                gas = random.randint(0, 500)  # Random gas reading
                flame = random.choice([0, 1])  # Random flame sensor
                sensor_alert = (temp > 60 or gas > 1000 or flame == 0)
                sensor_connection_status = "Test Mode"
                if frame_count % 30 == 0:  # Print every 30 frames (1 second)
                    print(f"Test mode sensor data: Temp={temp:.1f}, Gas={gas}, Flame={flame}")
            elif sensors:
                temp = sensors.get("temp", 25.0)
                gas = sensors.get("gas", 0)
                flame = sensors.get("flame", 1)
                sensor_alert = (temp > 60 or gas > 1000 or flame == 0)
                sensor_connection_status = "Connected"
                if frame_count % 30 == 0:  # Print every 30 frames (1 second)
                    print(f"Sensor data updated: Temp={temp}, Gas={gas}, Flame={flame}")
            else:
                # Use fallback values if no sensor data
                if frame_count > 10:
                    sensor_connection_status = "No Data"
                if frame_count % 60 == 0:  # Print every 60 frames (2 seconds)
                    print(f"No sensor data received, using fallback values: Temp={temp}, Gas={gas}, Flame={flame}")

            # ---- Step 3: Fusion Decision ----
            yolo_status = "🔥 Fire Detected" if fire_detected else "✅ No Fire"
            
            if fire_detected and sensor_alert:
                fusion_status = "🚨 FIRE CONFIRMED!"
                color = (0, 0, 255)  # red
                if not alert_active:
                    send_alert_to_esp32(ser, "on")
                    alert_active = True
            else:
                fusion_status = "✅ SAFE / NO FIRE"
                color = (0, 255, 0)  # green
                if alert_active:
                    send_alert_to_esp32(ser, "off")
                    alert_active = False

            # ---- Step 4: Clean Frame (No Overlay) ----
            # No overlay added to keep video feed clean

            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = base64.b64encode(buffer).decode('utf-8')

            # Prepare status data for frontend
            status = {
                "yolo": yolo_status,
                "fusion": fusion_status,
                "temp": temp,
                "gas": gas,
                "flame": flame,
                "sensor_status": sensor_connection_status,
                "com_port": com_port
            }
            
            # Debug: Print sensor data being sent
            if frame_count % 30 == 0:  # Print every 30 frames
                print(f"DEBUG: Sending sensor data - Temp: {temp}, Gas: {gas}, Flame: {flame}, Status: {sensor_connection_status}")

            socketio.emit('video_frame', {
                'camera_id': camera_id,
                'frame': frame_bytes,
                'detections': detections,
                'status': status
            })

            # No timer delay for maximum real-time performance

    except Exception as e:
        print(f"Error in generate_frames: {e}")
    finally:
        # Turn off alert before cleanup
        if camera_id in active_serial_connections and active_serial_connections[camera_id]:
            send_alert_to_esp32(active_serial_connections[camera_id], "off")
        release_camera(camera_id)


@socketio.on('start_stream')
def handle_start_stream(data):
    camera_id = data['camera_id']
    camera_index = data['camera_index']
    com_port = data.get('com_port', 'COM6')  # Default to COM6 if not specified
    # Always use best.pt model for all detections
    model_name = 'best'

    if camera_id not in active_streams:
        active_streams[camera_id] = True
        thread = threading.Thread(target=generate_frames, args=(camera_id, camera_index, model_name, com_port))
        thread.daemon = True
        thread.start()

@socketio.on('stop_stream')
def handle_stop_stream(data):
    camera_id = data['camera_id']
    release_camera(camera_id)

@socketio.on('manual_buzzer')
def handle_manual_buzzer(data):
    camera_id = data['camera_id']
    buzzer_state = data['state']  # 'on' or 'off'
    
    success = manual_buzzer_control(camera_id, buzzer_state)
    
    # Emit response back to client
    emit('buzzer_response', {
        'camera_id': camera_id,
        'state': buzzer_state,
        'success': success
    })

@app.route('/api/location/search', methods=['GET'])
def search_location():
    query = request.args.get('q')
    try:
        locations = geolocator.geocode(query, exactly_one=False, limit=5)
        results = []
        for loc in locations:
            results.append({
                'display_name': loc.address,
                'lat': loc.latitude,
                'lon': loc.longitude
            })
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/detections', methods=['GET'])
def get_detections():
    camera_id = request.args.get('camera_id')
    object_type = request.args.get('object_type')
    
    # Build query
    query = {}
    if camera_id:
        query['camera_id'] = camera_id
    if object_type:
        query['object_detected'] = object_type
    
    # Get results from MongoDB
    results = list(detections_collection.find(query).sort('detection_time', -1).limit(100))
    
    # Convert ObjectId to string for JSON serialization
    for result in results:
        result['_id'] = str(result['_id'])
    
    return jsonify(results)
# def get_detections():
#     try:
#         detections = list(detections_collection.find().sort("detection_date", -1))
#         return jsonify(detections), 200
#     except Exception as e:
#         return jsonify({"error": str(e)}), 500

@app.route('/api/test-sensors', methods=['GET'])
def test_sensors():
    """Test endpoint to check sensor data"""
    com_port = request.args.get('com_port', 'COM6')
    try:
        ser = connect_serial(com_port)
        if ser:
            sensors = read_sensors(ser)
            ser.close()
            if sensors:
                return jsonify({
                    'status': 'success',
                    'com_port': com_port,
                    'sensor_data': sensors
                })
            else:
                return jsonify({
                    'status': 'connected',
                    'com_port': com_port,
                    'message': 'Connected but no sensor data received'
                })
        else:
            return jsonify({
                'status': 'error',
                'com_port': com_port,
                'message': 'Could not connect to ESP32'
            })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'com_port': com_port,
            'message': str(e)
        })

@app.route('/api/ai-assist', methods=['POST', 'OPTIONS'])
def ai_assist():
    logger.debug(f"Received {request.method} request to /api/ai-assist")
    
    # Handle preflight request
    if request.method == 'OPTIONS':
        logger.debug("Handling OPTIONS request")
        response = jsonify({'status': 'ok'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization,Accept')
        response.headers.add('Access-Control-Allow-Methods', 'POST,OPTIONS')
        return response
        
    try:
        logger.debug("Received request data: %s", request.json)
        data = request.json
        prompt = data.get('prompt')
        
        if not prompt:
            logger.error("No prompt provided in request")
            return jsonify({'error': 'Prompt is required'}), 400

        if not groq_client:
            logger.error("Groq client is not initialized")
            return jsonify({'error': 'AI service is not available. Please check server logs.'}), 500

        logger.info("Sending request to Groq API with prompt: %s", prompt)
        
        # Get completion from Groq
        completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": """You are an AI assistant specialized in analyzing surveillance and detection data. 
                    Provide insights, patterns, and recommendations based on the detection data.
                    Format your response in a clear, structured way with sections for:
                    - Key Findings
                    - Patterns Identified
                    - Recommendations
                    - Risk Assessment"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model="llama3-70b-8192",
            temperature=0.3,
            max_tokens=1024,
        )

        response_content = completion.choices[0].message.content
        logger.info("Received response from Groq API")
        logger.debug("Response content: %s", response_content)

        response = jsonify({
            'summary': response_content
        })
        response.headers.add('Access-Control-Allow-Origin', '*')
        return response

    except Exception as e:
        logger.error("Error in AI assist endpoint: %s", str(e), exc_info=True)
        error_response = jsonify({'error': str(e)})
        error_response.headers.add('Access-Control-Allow-Origin', '*')
        return error_response, 500

@app.route('/api/training-results', methods=['GET'])
def get_training_results():
    """Get training results from CSV file"""
    try:
        import csv
        import os
        
        csv_path = os.path.join(os.path.dirname(__file__), 'results.csv')
        
        if not os.path.exists(csv_path):
            return jsonify({'error': 'Results CSV file not found'}), 404
        
        results = []
        with open(csv_path, 'r') as file:
            csv_reader = csv.DictReader(file)
            for row in csv_reader:
                # Convert string values to appropriate types
                processed_row = {
                    'epoch': int(row['epoch']),
                    'time': float(row['time']),
                    'train_box_loss': float(row['train/box_loss']),
                    'train_cls_loss': float(row['train/cls_loss']),
                    'train_dfl_loss': float(row['train/dfl_loss']),
                    'precision': float(row['metrics/precision(B)']),
                    'recall': float(row['metrics/recall(B)']),
                    'mAP50': float(row['metrics/mAP50(B)']),
                    'mAP50_95': float(row['metrics/mAP50-95(B)']),
                    'val_box_loss': float(row['val/box_loss']),
                    'val_cls_loss': float(row['val/cls_loss']),
                    'val_dfl_loss': float(row['val/dfl_loss']),
                    'lr_pg0': float(row['lr/pg0']),
                    'lr_pg1': float(row['lr/pg1']),
                    'lr_pg2': float(row['lr/pg2'])
                }
                results.append(processed_row)
        
        response = jsonify(results)
        response.headers.add('Access-Control-Allow-Origin', '*')
        return response
        
    except Exception as e:
        logger.error(f"Error reading training results: {str(e)}")
        error_response = jsonify({'error': str(e)})
        error_response.headers.add('Access-Control-Allow-Origin', '*')
        return error_response, 500

if __name__ == '__main__':
    logger.info("Starting Flask server...")
    socketio.run(app, debug=True, port=5000, host='0.0.0.0')
