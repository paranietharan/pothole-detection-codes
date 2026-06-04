import cv2
import argparse
import time
import collections
import os
import sys

# Check for required libraries
try:
    from ultralytics import YOLO
except ImportError:
    print("Error: 'ultralytics' is not installed. Please run: pip install ultralytics")
    sys.exit(1)

try:
    import pygame
    pygame.mixer.init()
    SOUND_AVAILABLE = True
except ImportError:
    print("Warning: 'pygame' not found. Sound alerts disabled. Install with: pip install pygame")
    SOUND_AVAILABLE = False

def play_alert_sound():
    """Plays an alert sound if available."""
    if SOUND_AVAILABLE:
        # Look for an 'alert.wav' file in the current directory
        if os.path.exists('alert.wav'):
            pygame.mixer.music.load('alert.wav')
            pygame.mixer.music.play()
        else:
            # Fallback: System console beep
            print('\a', end='', flush=True)

def main():
    parser = argparse.ArgumentParser(description="Real-time Pothole and Road Damage Detection")
    
    # --- Configuration Arguments ---
    parser.add_argument('--source', type=str, default='0', 
                        help="Video file path or '0' for webcam (default: 0)")
    parser.add_argument('--model', type=str, default='models/best.pt', 
                        help="Path to the trained YOLOv8 model weights (default: best.pt)")
    parser.add_argument('--n', type=int, default=10, 
                        help="Number of frames for temporal voting window (default: 10)")
    parser.add_argument('--m', type=int, default=5, 
                        help="Allowed missed detections. Alert triggers if >= n-m frames detect (default: 2)")
    parser.add_argument('--conf', type=float, default=0.25, 
                        help="Confidence threshold for detections (default: 0.25)")
    parser.add_argument('--classes', nargs='+', 
                        default=['longitudinal_crack', 'transverse_crack', 'alligator_crack', 'pothole'],
                        help="Classes to alert on (default: all 4 classes)")
    args = parser.parse_args()


    print(f"Loading model from {args.model}...")
    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found!")
        sys.exit(1)
        
    model = YOLO(args.model)
    class_names = model.names
    '''
    0: 'longitudinal_crack'
    1: 'transverse_crack'
    2: 'alligator_crack'
    3: 'pothole'
    '''
    
    # Map requested class names to their IDs
    alert_class_ids = []
    for cls_name in args.classes:
        for k, v in class_names.items():
            if v.lower() == cls_name.lower():
                alert_class_ids.append(k)
                
    if not alert_class_ids:
        print("Warning: No matching classes found. Defaulting to all classes.")
        alert_class_ids = list(class_names.keys())

    print(f"Alerting on classes: {[class_names[i] for i in alert_class_ids]}")

    # --- Initialize Video Capture ---
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)
        
    if not cap.isOpened():
        print(f"Error: Could not open video source '{args.source}'")
        sys.exit(1)

    # --- Temporal Majority Voting Setup ---
    n = args.n
    threshold = n - args.m
    if threshold < 1: threshold = 1  # Safety check
        
    detection_window = collections.deque(maxlen=n)
    for _ in range(n):
        detection_window.append(0)  # Initialize with zeros
        
    is_alert_active = False
    last_alert_time = 0
    alert_cooldown = 2.0  # Seconds to wait before playing sound again

    print("Starting detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or failed to read frame.")
            break

        # Run inference
        results = model(frame, conf=args.conf, verbose=False)
        
        frame_has_detection = False
        detected_classes_in_frame = set()
        
        # Process results
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for cls_id in boxes.cls.cpu().numpy():
                    cls_id = int(cls_id)
                    if cls_id in alert_class_ids:
                        frame_has_detection = True
                        detected_classes_in_frame.add(class_names[cls_id])
                        
            # Get the frame with bounding boxes drawn
            annotated_frame = result.plot() 
            
        # --- Logic: Temporal Voting ---
        detection_window.append(1 if frame_has_detection else 0)
        current_detections = sum(detection_window)
        
        if current_detections >= threshold:
            if not is_alert_active:
                is_alert_active = True
                print(f"\nALERT: Road damage detected! Types: {', '.join(detected_classes_in_frame)}")
                
            # Play sound with cooldown
            current_time = time.time()
            if current_time - last_alert_time > alert_cooldown:
                play_alert_sound()
                last_alert_time = current_time
                
            # Draw Red Alert Box on Screen
            alert_text = "ALERT: " + ", ".join(detected_classes_in_frame).upper()
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_width, text_height), baseline = cv2.getTextSize(alert_text, font, 0.8, 2)
            
            cv2.rectangle(annotated_frame, (10, 10), (20 + text_width, 20 + text_height + baseline + 10), (0, 0, 255), -1)
            cv2.putText(annotated_frame, alert_text, (15, 15 + text_height + baseline), 
                        font, 0.8, (255, 255, 255), 2)
        else:
            if is_alert_active:
                print("\nAlert cleared.")
            is_alert_active = False
            
        # Draw Voting Status at the bottom
        status_text = f"Voting: {current_detections}/{n} (Threshold: {threshold})"
        cv2.putText(annotated_frame, status_text, (10, annotated_frame.shape[0] - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Show the video feed
        cv2.imshow("Pothole & Road Damage Detection", annotated_frame)

        # Quit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    if SOUND_AVAILABLE:
        pygame.mixer.quit()

if __name__ == "__main__":
    main()