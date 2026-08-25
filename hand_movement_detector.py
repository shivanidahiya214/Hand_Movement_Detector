import cv2
import numpy as np
import os
import time
from collections import deque
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections
from mediapipe import Image, ImageFormat


def detect_gesture(hand_landmarks):
    """
    Detect simple hand gestures based on landmark positions.
    Returns: gesture name string or "Unknown"
    """
    if not hand_landmarks:
        return "Unknown"
    
    landmarks = hand_landmarks[0]  # Get first hand's landmarks
    
    # Get key landmark positions (normalized 0-1)
    # Finger tips: 4(thumb), 8(index), 12(middle), 16(ring), 20(pinky)
    # Finger MCPs (knuckles): 2(thumb), 5(index), 9(middle), 13(ring), 17(pinky)
    # Finger PIPs: 3(thumb), 6(index), 10(middle), 14(ring), 18(pinky)
    
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]
    
    thumb_mcp = landmarks[2]
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    ring_mcp = landmarks[13]
    pinky_mcp = landmarks[17]
    
    thumb_ip = landmarks[3]
    index_pip = landmarks[6]
    middle_pip = landmarks[10]
    ring_pip = landmarks[14]
    pinky_pip = landmarks[18]
    
    wrist = landmarks[0]
    
    # Check if fingers are extended (tip above PIP for index/middle/ring/pinky)
    # For thumb, check if tip is to the side of IP joint
    index_extended = index_tip.y < index_pip.y
    middle_extended = middle_tip.y < middle_pip.y
    ring_extended = ring_tip.y < ring_pip.y
    pinky_extended = pinky_tip.y < pinky_pip.y
    
    # Thumb extended: tip x is further from wrist than IP joint (for right hand, mirrored)
    thumb_extended = abs(thumb_tip.x - wrist.x) > abs(thumb_ip.x - wrist.x)
    
    extended_count = sum([thumb_extended, index_extended, middle_extended, ring_extended, pinky_extended])
    
    # Gesture detection logic
    # Fist: no fingers extended
    if extended_count == 0:
        return "Fist"
    
    # Open Hand: all fingers extended
    if extended_count >= 4:
        return "Open Hand"
    
    # Peace Sign: index and middle extended, others folded
    if index_extended and middle_extended and not ring_extended and not pinky_extended:
        return "Peace Sign"
    
    # Thumbs Up: only thumb extended, pointing up
    if thumb_extended and not index_extended and not middle_extended and not ring_extended and not pinky_extended:
        # Check if thumb is pointing up (tip y < mcp y)
        if thumb_tip.y < thumb_mcp.y:
            return "Thumbs Up"
    
    return "Unknown"


def main():
    # Initialize MediaPipe HandLandmarker with LIVE_STREAM mode for real-time webcam
    base_options = BaseOptions(model_asset_path='hand_landmarker.task')

    # Variables for movement detection
    prev_x = None
    prev_y = None
    movement_threshold = 25  # Increased threshold to reduce false detection
    movement_text = "No Movement Detected"
    hand_detected = False
    results_buffer = []
    
    # FPS calculation
    fps = 0
    frame_count = 0
    start_time = time.time()
    
    # Movement history (last 5 movements)
    movement_history = deque(maxlen=5)
    last_movement = None
    movement_cooldown = 0  # Frames to wait before detecting new movement
    
    # Gesture detection
    current_gesture = "Unknown"
    
    # Screenshot folder
    screenshot_folder = "screenshots"
    if not os.path.exists(screenshot_folder):
        os.makedirs(screenshot_folder)
        print(f"Created screenshots folder: {screenshot_folder}")
    
    # For smoothing movement detection
    position_buffer = deque(maxlen=3)

    def result_callback(result, output_image, timestamp_ms):
        nonlocal results_buffer
        results_buffer.append((result, timestamp_ms))

    options = HandLandmarkerOptions(
        base_options=base_options,
        running_mode=VisionTaskRunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=result_callback
    )

    hand_landmarker = HandLandmarker.create_from_options(options)

    # Open webcam
    cap = cv2.VideoCapture(0)
    
    # Check if webcam opened successfully
    if not cap.isOpened():
        print("ERROR: Could not open webcam!")
        print("Please check:")
        print("  - Webcam is connected")
        print("  - No other application is using the webcam")
        print("  - Camera permissions are granted")
        return

    print("Hand Movement Detector Started!")
    print("Press 'q' to quit")
    print("Press 's' to take screenshot")
    print("Move your hand LEFT, RIGHT, UP, or DOWN to see detection")
    print("Try gestures: Open Hand, Fist, Thumbs Up, Peace Sign")

    timestamp_ms = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Failed to read from webcam")
            break

        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)

        # Get frame dimensions
        height, width = frame.shape[:2]

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)

        # Send frame for async detection
        hand_landmarker.detect_async(mp_image, timestamp_ms)
        timestamp_ms += 33  # ~30 FPS

        # Calculate FPS
        frame_count += 1
        elapsed_time = time.time() - start_time
        if elapsed_time > 1.0:
            fps = frame_count / elapsed_time
            frame_count = 0
            start_time = time.time()

        # Process any available results
        if results_buffer:
            result, _ = results_buffer.pop(0)

            if result.hand_landmarks:
                hand_detected = True
                for hand_landmarks in result.hand_landmarks:
                    # Draw hand landmarks and connections
                    drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        HandLandmarksConnections.HAND_CONNECTIONS,
                        drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        drawing_utils.DrawingSpec(color=(255, 0, 0), thickness=2)
                    )

                    # Detect gesture
                    current_gesture = detect_gesture(result.hand_landmarks)

                    # Get wrist landmark (landmark 0) as reference point
                    wrist = hand_landmarks[0]
                    current_x = int(wrist.x * width)
                    current_y = int(wrist.y * height)

                    # Add to position buffer for smoothing
                    position_buffer.append((current_x, current_y))
                    
                    # Use smoothed position (average of last few frames)
                    if len(position_buffer) > 0:
                        avg_x = int(sum(p[0] for p in position_buffer) / len(position_buffer))
                        avg_y = int(sum(p[1] for p in position_buffer) / len(position_buffer))
                    else:
                        avg_x, avg_y = current_x, current_y

                    # Draw circle at wrist position for visual reference
                    cv2.circle(frame, (avg_x, avg_y), 10, (0, 0, 255), -1)

                    # Detect movement by comparing with previous position
                    if prev_x is not None and prev_y is not None and movement_cooldown == 0:
                        dx = avg_x - prev_x
                        dy = avg_y - prev_y

                        # Check horizontal movement (LEFT/RIGHT)
                        if abs(dx) > movement_threshold:
                            new_movement = "RIGHT" if dx > 0 else "LEFT"
                            if new_movement != last_movement:
                                movement_text = new_movement
                                movement_history.append(new_movement)
                                last_movement = new_movement
                                movement_cooldown = 10  # Cooldown frames

                        # Check vertical movement (UP/DOWN)
                        if abs(dy) > movement_threshold:
                            new_movement = "DOWN" if dy > 0 else "UP"
                            if new_movement != last_movement:
                                movement_text = new_movement
                                movement_history.append(new_movement)
                                last_movement = new_movement
                                movement_cooldown = 10  # Cooldown frames

                    # Update previous position (use smoothed)
                    prev_x = avg_x
                    prev_y = avg_y
            else:
                # No hand detected - reset previous position and status
                hand_detected = False
                prev_x = None
                prev_y = None
                position_buffer.clear()
                movement_cooldown = 0
        
        # Decrease movement cooldown
        if movement_cooldown > 0:
            movement_cooldown -= 1

        # === DRAW UI ELEMENTS ===
        
        # Title at top center
        cv2.putText(
            frame,
            "HAND MOVEMENT DETECTOR",
            (width // 2 - 200, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        # Hand detection status
        status_text = "Hand Detected" if hand_detected else "No Hand Detected"
        status_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.putText(
            frame,
            status_text,
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2
        )

        # Current gesture
        gesture_color = (255, 255, 0) if current_gesture != "Unknown" else (128, 128, 128)
        cv2.putText(
            frame,
            f"Gesture: {current_gesture}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            gesture_color,
            2
        )

        # Current movement direction
        movement_color = (0, 255, 255) if movement_text != "No Movement Detected" else (128, 128, 128)
        cv2.putText(
            frame,
            f"Movement: {movement_text}",
            (20, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            movement_color,
            2
        )

        # FPS counter
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (width - 120, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Movement History
        cv2.putText(
            frame,
            "Recent Movements:",
            (20, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1
        )
        for i, move in enumerate(list(movement_history)[-5:]):
            cv2.putText(
                frame,
                f"  {move}",
                (30, 260 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

        # Instructions at bottom
        cv2.putText(
            frame,
            "Press 'q' to quit  |  Press 's' for screenshot",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        # Show frame
        cv2.imshow('Hand Movement Detector', frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save screenshot
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(screenshot_folder, f"hand_detection_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    hand_landmarker.close()
    print("Hand Movement Detector Stopped!")


if __name__ == "__main__":
    main()