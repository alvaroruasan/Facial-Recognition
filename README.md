# 🧠 Facial Recognition & Attendance System

A real-time facial recognition application developed in **Python** that uses a computer's webcam to detect and identify known faces.

The system compares detected faces against a predefined database of facial images and automatically records recognized individuals along with their detection timestamps.

## ✨ Features

- **Real-Time Face Detection:** Captures and processes video using the computer's webcam.
- **Facial Recognition:** Identifies known individuals using facial encodings.
- **Face Matching:** Compares detected faces against previously registered faces.
- **Automatic Logging:** Records recognized individuals and their first detection time.
- **CSV Data Storage:** Saves detection records in a CSV file named according to the current date.
- **Unknown Face Detection:** Labels unrecognized individuals as "Unknown".

## 🛠️ Technologies

- Python
- OpenCV
- face_recognition
- NumPy
- CSV

## ⚙️ How It Works

1. The application loads images of previously registered individuals.
2. It extracts facial encodings from each reference image.
3. The webcam captures video frames in real time.
4. Detected faces are compared with the registered facial encodings.
5. Recognized individuals are recorded in a CSV file with their detection time.
6. The application continues running until the user presses `Q`.

## 🚀 Learning Objectives

This project allowed me to explore practical applications of:

- Computer Vision.
- Facial Recognition.
- Image Processing.
- Real-Time Video Analysis.
- Data Management using CSV files.

## ▶️ Execution

Install the required dependencies:

```bash
pip install opencv-python numpy face_recognition
```

Make sure the reference images are available in the project directory and run:

```bash
python Facial_Recognition.py
```

Press `Q` to close the application.

---

**Developed as a practical project to explore facial recognition, computer vision and real-time data processing using Python.**
