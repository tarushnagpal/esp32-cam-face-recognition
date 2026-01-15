# 🏠 ESP32-CAM Face Recognition System

A real-time face detection and recognition system using ESP32-CAM and Python. Automatically identifies and tracks people, stores detection history, and provides a beautiful web dashboard with analytics.

![System Architecture](https://img.shields.io/badge/ESP32--CAM-MJPEG%20Stream-blue) ![Python](https://img.shields.io/badge/Python-3.8%2B-green) ![Flask](https://img.shields.io/badge/Flask-Web%20Server-lightgrey)

## ✨ Features

- 🎥 **Real-time MJPEG Streaming** from ESP32-CAM
- 👤 **Automatic Face Detection & Recognition** using face_recognition library
- 📊 **Detection Timeline** with 30-second bucketing and graphical visualization
- 🔀 **Smart Person Merging** to consolidate duplicate detections
- 💾 **Automatic Data Backup** every 60 seconds
- 🌐 **Beautiful Web Dashboard** with Chart.js graphs
- 🖼️ **Face Image Gallery** - latest 5 images per person
- 📈 **Statistics & Analytics** - detection counts, timelines, and trends

## 🎯 How It Works

```
ESP32-CAM → MJPEG Stream → Flask Server → Face Detection → Recognition → Storage
                                                                           ↓
                                                                    Web Dashboard
```

1. **ESP32-CAM** captures video and streams it as MJPEG
2. **Flask Server** consumes the stream and extracts JPEG frames
3. **Face Detection** identifies faces in each frame
4. **Face Recognition** matches faces against known persons using embeddings
5. **Storage** saves face crops, full images, and detection timestamps
6. **Web Dashboard** displays analytics, graphs, and allows person management

## 📋 Requirements

### Hardware
- ESP32-CAM module (AI-Thinker)
- USB-to-Serial adapter (for programming)
- 5V power supply
- WiFi network

### Software

**Python Dependencies:**
(Would recommend using a venv here)
```bash
pip install -r requirements.txt
```

**Arduino IDE:**
- ESP32 Board Package
- ESP32 Camera Library (included)

## 🚀 Quick Start

### 1. Setup ESP32-CAM

1. Open `esp32_cam_stream.ino` in Arduino IDE
2. Update WiFi credentials:
```cpp
const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";
```
3. Select **AI Thinker ESP32-CAM** board (This could vary depending on your chip, but this should mostly work for enthusiast boards)
4. Upload the code
5. Note the IP address from Serial Monitor (e.g., `192.168.1.100`)
6. Stream will be available at `http://192.168.1.100:81/stream`

### 2. Setup Python Server

1. Install dependencies
```bash
pip install -r requirements.txt
```

2. Update ESP32-CAM IP in `server.py`:
```python
ESP32_STREAM_URL = "http://192.168.1.100:81/stream"
```

3. Run the server
```bash
python server.py
```

4. Open web dashboard at `http://localhost:5000`

## 📁 Project Structure

```
esp32-cam-face-recognition/
├── esp32_cam_stream.ino      # ESP32-CAM MJPEG streaming code
├── server.py                 # Flask server with face recognition
├── templates/
│   └── index.html           # Web dashboard template
├── entrance_monitoring/     # Auto-created data folder
│   ├── faces/              # Face crops per person
│   │   ├── person_1/
│   │   ├── person_2/
│   │   └── ...
│   ├── full_images/        # Full scene captures
│   ├── face_encodings.pkl  # Face recognition embeddings
│   └── detections.json     # Detection timestamp history
└── README.md
```

## 🎛️ Configuration

### ESP32-CAM Settings

```cpp
config.frame_size = FRAMESIZE_SVGA;  // 800x600 (change for different resolution)
config.jpeg_quality = 10;            // 0-63, lower = better quality
```

### Python Server Settings

```python
TOLERANCE = 0.5              # Face matching strictness (lower = stricter)
MIN_FACE_SIZE = 50          # Minimum face size in pixels
MAX_ENCODINGS_PER_PERSON = 20  # Encodings stored per person
MAX_FILES_PER_PERSON = 50   # Images kept per person
MAX_FULL_IMAGES = 100       # Total full images stored
MODEL = 'hog'               # 'hog' (CPU) or 'cnn' (GPU)
```

## 🔧 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web dashboard |
| `/api/persons` | GET | List all persons with stats |
| `/api/detections/<person_id>` | GET | Detection timeline for person |
| `/api/merge` | POST | Merge two persons |
| `/stream/status` | GET | Stream connection status |
| `/stream/reconnect` | POST | Reconnect to stream |
| `/image/<person_id>/<filename>` | GET | Serve face image |
| `/reset` | POST | Reset all data |

## 🔀 Merging Duplicate Persons

The system sometimes creates duplicate entries for the same person. Use the merge feature:

1. Click **"🔀 Merge Persons"** button
2. Select person to merge FROM (left column) - will be deleted
3. Select person to merge INTO (right column) - will keep all data
4. Click **"Merge Persons"**
5. Confirm the action

This combines:
- ✅ All face images
- ✅ Face encodings (keeps best 20)
- ✅ Detection history (chronologically sorted)

## 📊 Understanding the Dashboard

### Person Cards
Each person has a card showing:
- **5 Latest Images** - Recent face captures
- **Detection Count** - Total times detected
- **Image Count** - Total face images stored
- **Encodings** - Number of face embeddings stored
- **Last Seen** - Time since last detection

### Detection Graphs
Interactive charts show detection frequency over time:
- **X-axis**: Time
- **Y-axis**: Detection count per 30-second bucket
- **Time ranges**: 1 hour, 6 hours, 24 hours, 7 days

## 🔍 How Face Recognition Works

1. **Face Detection**: Identifies face locations in frame
2. **Encoding**: Converts face to 128-dimensional vector
3. **Comparison**: Compares new encoding against known persons
4. **Matching**: If distance < threshold, person identified
5. **Learning**: Stores diverse encodings for each person

**Tolerance**: Controls matching sensitivity
- Lower (0.4) = Stricter, fewer false positives
- Default (0.6) = Balanced
- Higher (0.8) = Looser, more matches but more false positives

## 🐛 Troubleshooting

### ESP32-CAM won't connect
- Check WiFi credentials
- Ensure 5V power supply (3.3V insufficient)
- Use GPIO0 to GND for programming mode
- Reset after upload

### No faces detected
- Ensure good lighting
- Check camera focus
- Verify MIN_FACE_SIZE setting
- Test stream URL in browser

### Slow processing
- Use `MODEL = 'cnn'` with GPU
- Reduce ESP32-CAM resolution
- Increase TOLERANCE slightly

### Stream disconnects
- Check network stability
- Auto-reconnection happens every 5 seconds
- Use `/stream/reconnect` endpoint

## 🎓 Technical Details

### MJPEG Stream Format
```
HTTP/1.1 200 OK
Content-Type: multipart/x-mixed-replace;boundary=123456789000000000000987654321

--123456789000000000000987654321
Content-Type: image/jpeg
Content-Length: 15234

[JPEG BINARY DATA]
--123456789000000000000987654321
...
```

### Face Encoding
- Uses dlib's ResNet-based model
- Produces 128-dimensional embeddings
- Euclidean distance for comparison
- Stores up to 20 diverse encodings per person

### Data Persistence
- **face_encodings.pkl**: Pickle file with embeddings
- **detections.json**: JSON with ISO timestamp strings
- Auto-backup every 60 seconds
- Survives server restarts

## 📝 License

MIT License - Feel free to use and modify

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 🙏 Acknowledgments

- [face_recognition](https://github.com/ageitgey/face_recognition) library by Adam Geitgey
- ESP32-CAM community for excellent hardware
- Chart.js for beautiful graphs

## 📧 Support

For issues and questions:
- Open a GitHub issue
- Check existing issues first
- Include ESP32-CAM model and Python version

---

Made with ❤️ using ESP32-CAM and Python