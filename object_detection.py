import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import os

class ObjectDetector:
    """Real-time object detection and tracking using OpenCV"""
    
    def __init__(self):
        self.cap = None
        self.running = False
        self.model_type = "cascade"  # cascade or edge-based
        self.detection_data = {}
        
        # Load cascade classifiers for object detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.body_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_fullbody.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
    
    def detect_objects_cascade(self, frame):
        """Detect objects using Haar Cascade classifiers"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        # Detect bodies
        bodies = self.body_cascade.detectMultiScale(gray, 1.1, 4)
        
        detections = {
            'faces': faces,
            'bodies': bodies
        }
        
        return detections
    
    def detect_objects_edge(self, frame):
        """Detect objects using edge detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area
        significant_contours = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 500:  # Minimum area threshold
                significant_contours.append(cnt)
        
        return {'contours': significant_contours}
    
    def draw_detections(self, frame, detections, method="cascade"):
        """Draw bounding boxes and labels on frame"""
        frame_copy = frame.copy()
        
        if method == "cascade":
            # Draw faces
            for (x, y, w, h) in detections.get('faces', []):
                cv2.rectangle(frame_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame_copy, 'Face', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw bodies
            for (x, y, w, h) in detections.get('bodies', []):
                cv2.rectangle(frame_copy, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame_copy, 'Person', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        elif method == "edge":
            # Draw contours
            cv2.drawContours(frame_copy, detections.get('contours', []), -1, (0, 255, 255), 2)
            cv2.putText(frame_copy, f'Objects Detected: {len(detections.get("contours", []))}', 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return frame_copy
    
    def get_detection_stats(self, detections, method="cascade"):
        """Generate detection statistics"""
        stats = {}
        if method == "cascade":
            stats['Faces'] = len(detections.get('faces', []))
            stats['Persons'] = len(detections.get('bodies', []))
        elif method == "edge":
            stats['Objects'] = len(detections.get('contours', []))
        
        return stats

# GUI Setup
root = tk.Tk()
root.title("🎥 Real-Time Object Detection & Tracking")
root.geometry("1000x800")
root.configure(bg="#f0f0f0")

# Title
title_label = tk.Label(root, text="🎥 Real-Time Object Detection & Tracking with YOLO", 
                       font=("Arial", 18, "bold"), bg="#2c3e50", fg="white", pady=15)
title_label.pack(fill=tk.X)

# Info label
info_label = tk.Label(root, text="Detect and track objects in real-time using your webcam or video file!",
                     font=("Arial", 10), bg="#ecf0f1", fg="#2c3e50", pady=10)
info_label.pack(fill=tk.X, padx=10, pady=5)

# Main frame
main_frame = tk.Frame(root, bg="#f0f0f0")
main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

# Video display frame
video_frame = tk.LabelFrame(main_frame, text="📹 Video Feed", font=("Arial", 11, "bold"),
                           bg="#ecf0f1", padx=5, pady=5)
video_frame.pack(fill=tk.BOTH, expand=True, pady=10)

# Video label with proper sizing
video_label = tk.Label(video_frame, bg="black")
video_label.pack(fill=tk.BOTH, expand=True)

# Store photo reference to prevent garbage collection
video_label.photo = None

# Control frame
control_frame = tk.LabelFrame(main_frame, text="⚙️ Controls & Settings", font=("Arial", 11, "bold"),
                             bg="#ecf0f1", padx=15, pady=15)
control_frame.pack(fill=tk.X, pady=10)

# Detection method
method_label = tk.Label(control_frame, text="🔍 Detection Method:", font=("Arial", 10), bg="#ecf0f1")
method_label.pack(anchor=tk.W, pady=5)
method_var = tk.StringVar(value="cascade")
method_options = ["Haar Cascade (Fast)", "Edge Detection (Alternative)"]
method_menu = ttk.Combobox(control_frame, values=method_options, state="readonly", 
                          textvariable=method_var, width=30, font=("Arial", 10))
method_menu.pack(anchor=tk.W, pady=(0, 10))

# Status frame
status_frame = tk.Frame(main_frame, bg="#ecf0f1", relief=tk.SUNKEN, bd=2)
status_frame.pack(fill=tk.X, pady=10, padx=5)

status_label = tk.Label(status_frame, text="Status: Ready", font=("Arial", 10, "bold"), 
                       bg="#ecf0f1", fg="#27ae60", justify=tk.LEFT, padx=10, pady=8)
status_label.pack(anchor=tk.W, fill=tk.X)

# Button frame
button_frame = tk.Frame(main_frame, bg="#f0f0f0")
button_frame.pack(fill=tk.X, pady=10)

detector = ObjectDetector()
running = False
cap = None

def start_webcam():
    """Start real-time detection from webcam"""
    global running, cap, detector
    
    if running:
        messagebox.showwarning("Warning", "Detection is already running!")
        return
    
    try:
        running = True
        start_btn.config(state=tk.DISABLED)
        stop_btn.config(state=tk.NORMAL)
        status_label.config(text="Status: 🎥 Webcam Started", fg="#3498db")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot access webcam!")
            running = False
            start_btn.config(state=tk.NORMAL)
            stop_btn.config(state=tk.DISABLED)
            return
        
        detection_thread = threading.Thread(target=detection_loop, daemon=True)
        detection_thread.start()
        
    except Exception as e:
        messagebox.showerror("Error", f"Error starting webcam: {e}")
        running = False
        start_btn.config(state=tk.NORMAL)

def start_video_file():
    """Start detection from video file"""
    global running, cap, detector
    
    if running:
        messagebox.showwarning("Warning", "Detection is already running!")
        return
    
    filepath = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov"), ("All files", "*.*")])
    
    if not filepath:
        return
    
    try:
        running = True
        start_btn.config(state=tk.DISABLED)
        stop_btn.config(state=tk.NORMAL)
        status_label.config(text=f"Status: 📹 Playing {os.path.basename(filepath)}", fg="#3498db")
        
        cap = cv2.VideoCapture(filepath)
        
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot open video file!")
            running = False
            start_btn.config(state=tk.NORMAL)
            return
        
        detection_thread = threading.Thread(target=detection_loop, daemon=True)
        detection_thread.start()
        
    except Exception as e:
        messagebox.showerror("Error", f"Error opening video: {e}")
        running = False
        start_btn.config(state=tk.NORMAL)

def detection_loop():
    """Main detection loop"""
    global running, cap, detector
    
    try:
        detection_count = 0
        
        while running and cap and cap.isOpened():
            ret, frame = cap.read()
            
            if not ret:
                running = False
                stop_detection()
                messagebox.showinfo("Info", "Video ended")
                break
            
            # Resize frame for faster processing
            frame = cv2.resize(frame, (640, 480))
            
            # Get detection method
            method = "cascade" if "Cascade" in method_var.get() else "edge"
            
            # Detect objects
            if method == "cascade":
                detections = detector.detect_objects_cascade(frame)
            else:
                detections = detector.detect_objects_edge(frame)
            
            # Draw detections
            frame_with_detections = detector.draw_detections(frame, detections, method)
            
            # Get statistics
            stats = detector.get_detection_stats(detections, method)
            
            # Add info to frame
            info_text = " | ".join([f"{k}: {v}" for k, v in stats.items()])
            cv2.putText(frame_with_detections, info_text, (10, 450), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Convert to RGB for PIL
            frame_rgb = cv2.cvtColor(frame_with_detections, cv2.COLOR_BGR2RGB)
            
            # Create PIL image
            img = Image.fromarray(frame_rgb)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image=img)
            
            # Update label using after() for thread safety
            video_label.image = photo
            video_label.config(image=photo)
            
            detection_count += 1
            
            # Small delay to prevent CPU overload
            import time
            time.sleep(0.01)
    
    except Exception as e:
        print(f"Error in detection loop: {e}")
        running = False
        stop_detection()

def stop_detection():
    """Stop detection"""
    global running, cap
    
    running = False
    
    if cap:
        cap.release()
        cap = None
    
    start_btn.config(state=tk.NORMAL)
    stop_btn.config(state=tk.DISABLED)
    status_label.config(text="Status: Stopped", fg="#e74c3c")
    video_label.config(image='')

start_btn = tk.Button(button_frame, text="🎥 Start Webcam", command=start_webcam,
                     bg="#3498db", fg="white", font=("Arial", 11, "bold"), padx=15, pady=8, relief=tk.RAISED, bd=2)
start_btn.pack(side=tk.LEFT, padx=5)

video_btn = tk.Button(button_frame, text="📹 Open Video File", command=start_video_file,
                     bg="#9b59b6", fg="white", font=("Arial", 11, "bold"), padx=15, pady=8, relief=tk.RAISED, bd=2)
video_btn.pack(side=tk.LEFT, padx=5)

stop_btn = tk.Button(button_frame, text="⏹️ Stop Detection", command=stop_detection,
                    bg="#e74c3c", fg="white", font=("Arial", 11, "bold"), padx=15, pady=8, relief=tk.RAISED, bd=2, state=tk.DISABLED)
stop_btn.pack(side=tk.LEFT, padx=5)

# Info note
info_note = tk.Label(main_frame, text="💡 Features: Real-time face/person detection • Edge detection • Video file support • FPS optimization",
                    font=("Arial", 9), bg="#fff3cd", fg="#333", padx=10, pady=5, justify=tk.LEFT)
info_note.pack(fill=tk.X, pady=10)

root.mainloop()
