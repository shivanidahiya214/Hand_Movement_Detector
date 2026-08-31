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

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
except ImportError:
    PYAUTOGUI_AVAILABLE = False
    print("Warning: pyautogui not installed. Gesture actions disabled. Install with: pip install pyautogui")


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
        # Thumb pointing down
        else:
            return "Thumbs Down"
    
    return "Unknown"


def perform_gesture_action(gesture):
    """
    Perform computer control actions based on gesture.
    Returns: (success: bool, message: str)
    """
    if not PYAUTOGUI_AVAILABLE:
        return False, "pyautogui not available"
    
    try:
        if gesture == "Thumbs Up":
            pyautogui.press("volumeup")
            return True, "Volume Up"
        elif gesture == "Thumbs Down":
            pyautogui.press("volumedown")
            return True, "Volume Down"
        elif gesture == "Peace Sign":
            pyautogui.press("playpause")
            return True, "Play/Pause"
    except Exception as e:
        return False, f"Action failed: {e}"
    
    return False, "Unknown gesture"


def take_screenshot(frame, screenshot_folder, trigger_name, screenshot_counter):
    """Capture and save a screenshot with timestamp and trigger name."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # Sanitize trigger name for filename
    safe_trigger = trigger_name.replace(" ", "").replace("/", "_")
    filename = os.path.join(screenshot_folder, f"screenshot_{screenshot_counter:03d}_{safe_trigger}_{timestamp}.jpg")
    cv2.imwrite(filename, frame)
    print(f"Screenshot saved: {filename} (Trigger: {trigger_name})")
    return filename


def main():
    # Initialize MediaPipe HandLandmarker with LIVE_STREAM mode for real-time webcam
    base_options = BaseOptions(model_asset_path='hand_landmarker.task')

    # Variables for movement detection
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
    
    # Movement state machine: WAITING -> MOVING -> RETURNING -> WAITING
    movement_state = "WAITING"  # WAITING, MOVING, RETURNING
    center_x = None
    center_y = None
    return_threshold = 30  # Distance from center to consider "returned"
    
    # Gesture detection
    current_gesture = "Unknown"
    
    # Screenshot folder
    screenshot_folder = "screenshots"
    if not os.path.exists(screenshot_folder):
        os.makedirs(screenshot_folder)
        print(f"Created screenshots folder: {screenshot_folder}")
    
    # Screenshot counter for sequential numbering
    screenshot_counter = 0
    # Last screenshot trigger for display
    last_screenshot_trigger = None
    last_screenshot_frame = 0
    screenshot_display_frames = 60  # Display trigger for 2 seconds
    # Pending movement screenshot (to capture after UI is drawn)
    pending_movement_screenshot = False
    pending_movement_name = None
    
    # Gesture action cooldowns (in frames, ~30 FPS)
    screenshot_cooldown = 0
    screenshot_cooldown_frames = 90  # 3 seconds cooldown
    action_cooldown = 0
    action_cooldown_frames = 60  # 2 seconds cooldown for other actions
    
    # Time-based hold tracking (replaces frame counters)
    gesture_hold_start_time = 0.0
    gesture_hold_threshold = 0.5  # Hold gesture for 0.5s to trigger action
    last_action_gesture = None
    
    # Gesture action state machine: WAITING -> HOLDING -> TRIGGERED -> RELEASED -> WAITING
    gesture_action_state = "WAITING"  # WAITING, HOLDING, TRIGGERED, RELEASED
    
    # Quit gesture (Fist held for 1.5s -> confirmation -> hold fist 1s to confirm)
    quit_hold_start_time = 0.0
    quit_hold_threshold = 1.5  # Hold Fist for 1.5s to trigger quit confirmation
    quit_cooldown = 0
    quit_cooldown_frames = 300  # 10 seconds cooldown after quit attempt
    quit_confirmation = False  # Whether quit confirmation is active
    quit_confirm_start_time = 0.0
    quit_confirm_threshold = 1.0  # Hold Fist again for 1s to confirm quit
    quit_confirmed = False  # Flag to indicate quit was confirmed via gesture
    
    # For smoothing movement detection
    position_buffer = deque(maxlen=5)  # Larger buffer for better smoothing
    # Center/neutral position (updated when hand returns to center area)
    center_x = None
    center_y = None
    # Movement thresholds (pixels from center)
    horizontal_threshold = 50  # Distance from center to trigger LEFT/RIGHT
    vertical_threshold = 50    # Distance from center to trigger UP/DOWN
    return_threshold = 40      # Distance from center to consider "returned"
    movement_state = "WAITING"  # WAITING, MOVING, RETURNING
    movement_cooldown = 0
    last_movement = None
    
    # Movement direction confirmation (require consistent direction over multiple frames)
    direction_buffer = deque(maxlen=5)  # Track recent movement directions
    confirm_frames_required = 3  # Frames needed to confirm direction
    last_confirmed_direction = None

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
    print("Move your hand LEFT, RIGHT, UP, or DOWN to trigger auto-screenshot")
    print("Gestures: Thumbs Up (Vol+), Thumbs Down (Vol-), Peace Sign (Play/Pause) - hold 0.5s")
    print("QUIT: Hold Fist for 1.5s (progress bar), then hold Fist 1s more to confirm (NO KEYBOARD NEEDED)")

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
        # Ensure contiguous array for MediaPipe (fixes IMAGE_DIMENSIONS warning)
        rgb_frame = np.ascontiguousarray(rgb_frame)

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

                    # Initialize center on first detection (after position buffer fills)
                    center_initialized = False
                    
                    # Draw circle at wrist position for visual reference
                    cv2.circle(frame, (avg_x, avg_y), 10, (0, 0, 255), -1)

                    # Initialize center position on first detection
                    if center_x is None or center_y is None:
                        if len(position_buffer) >= 3:
                            center_x = avg_x
                            center_y = avg_y
                            center_initialized = True
                            print(f"Center initialized at ({center_x}, {center_y})")

                    # Detect movement: compare smoothed position to center position
                    if center_x is not None and center_y is not None and movement_cooldown == 0:
                        # Displacement from center (accumulated distance from neutral)
                        dx = avg_x - center_x
                        dy = avg_y - center_y

                        if movement_state == "WAITING":
                            # Determine current frame's movement direction
                            current_direction = None
                            
                            # Horizontal movement (LEFT/RIGHT) - frame is mirrored so dx > 0 = LEFT
                            if abs(dx) > horizontal_threshold:
                                current_direction = "LEFT" if dx > 0 else "RIGHT"
                            # Vertical movement (UP/DOWN)
                            elif abs(dy) > vertical_threshold:
                                current_direction = "DOWN" if dy > 0 else "UP"
                            
                            # Add to direction buffer for confirmation
                            if current_direction:
                                direction_buffer.append(current_direction)
                            else:
                                direction_buffer.clear()
                            
                            # Confirm movement only if same direction detected consistently
                            if len(direction_buffer) >= confirm_frames_required:
                                # Check if all recent frames agree on direction
                                if all(d == direction_buffer[0] for d in direction_buffer):
                                    confirmed_direction = direction_buffer[0]
                                    if confirmed_direction != last_confirmed_direction:
                                        # Trigger movement ONCE
                                        movement_text = confirmed_direction
                                        movement_history.append(confirmed_direction)
                                        last_movement = confirmed_direction
                                        last_confirmed_direction = confirmed_direction
                                        movement_cooldown = 15
                                        movement_state = "MOVING"
                                        direction_buffer.clear()
                                        # Queue screenshot for movement
                                        if screenshot_cooldown == 0:
                                            pending_movement_screenshot = True
                                            pending_movement_name = f"Move{confirmed_direction}"

                        elif movement_state == "MOVING":
                            # Movement triggered, now wait for return to center
                            movement_state = "RETURNING"
                            direction_buffer.clear()

                        elif movement_state == "RETURNING":
                            # Check if hand returned to center area (reasonable return zone)
                            dist_from_center = max(abs(avg_x - center_x), abs(avg_y - center_y))
                            if dist_from_center < return_threshold:
                                # Hand returned to center - ready for next movement
                                movement_state = "WAITING"
                                # Update center to current smoothed position (with slight smoothing)
                                center_x = avg_x
                                center_y = avg_y
                                last_movement = None
                                last_confirmed_direction = None
                                movement_text = "No Movement Detected"
                                direction_buffer.clear()
            else:
                # No hand detected - reset previous position and status
                hand_detected = False
                center_x = None
                center_y = None
                movement_state = "WAITING"
                position_buffer.clear()
                direction_buffer.clear()
                movement_cooldown = 0
                last_confirmed_direction = None
        
        # Decrease movement cooldown
        if movement_cooldown > 0:
            movement_cooldown -= 1
        
        # Decrease quit cooldown
        if quit_cooldown > 0:
            quit_cooldown -= 1
        
        # === GESTURE-BASED ACTIONS ===
        
        # Decrease gesture action cooldowns
        if screenshot_cooldown > 0:
            screenshot_cooldown -= 1
        if action_cooldown > 0:
            action_cooldown -= 1
        
        # Handle gesture hold for deliberate actions (time-based with state machine)
        current_time = time.time()
        if hand_detected and current_gesture in ["Thumbs Up", "Thumbs Down", "Peace Sign"]:
            if gesture_action_state == "WAITING":
                # Start tracking hold time for this gesture
                if last_action_gesture != current_gesture:
                    gesture_hold_start_time = current_time
                    last_action_gesture = current_gesture
                gesture_action_state = "HOLDING"
            
            elif gesture_action_state == "HOLDING":
                # Check if hold duration reached threshold
                hold_duration = current_time - gesture_hold_start_time
                if hold_duration >= gesture_hold_threshold and action_cooldown == 0:
                    # Trigger action ONCE
                    success, message = perform_gesture_action(current_gesture)
                    if success:
                        print(f"Gesture Action: {message}")
                        action_cooldown = action_cooldown_frames
                    gesture_action_state = "TRIGGERED"
            
            elif gesture_action_state == "TRIGGERED":
                # Action triggered, wait for gesture release
                # Stay in TRIGGERED until gesture changes
                pass
            
            elif gesture_action_state == "RELEASED":
                # Gesture was released, ready for next detection
                gesture_action_state = "WAITING"
                last_action_gesture = None
                gesture_hold_start_time = 0.0
        else:
            # No hand or non-action gesture detected - reset gesture action state
            if gesture_action_state == "TRIGGERED":
                gesture_action_state = "RELEASED"
            elif gesture_action_state in ["HOLDING", "WAITING"]:
                gesture_action_state = "WAITING"
                gesture_hold_start_time = 0.0
                last_action_gesture = None
        
        # === QUIT GESTURE HANDLING ===
        # Fist held for 1.5s -> confirmation -> hold fist 1s to confirm
        current_time = time.time()
        if hand_detected and current_gesture == "Fist" and quit_cooldown == 0:
            if not quit_confirmation:
                # Phase 1: Hold fist to trigger confirmation
                if quit_hold_start_time == 0.0:
                    quit_hold_start_time = current_time
                hold_duration = current_time - quit_hold_start_time
                if hold_duration >= quit_hold_threshold:
                    quit_confirmation = True
                    quit_confirm_start_time = 0.0
            else:
                # Phase 2: Confirmation active - hold fist again to confirm quit
                if quit_confirm_start_time == 0.0:
                    quit_confirm_start_time = current_time
                confirm_duration = current_time - quit_confirm_start_time
                if confirm_duration >= quit_confirm_threshold:
                    quit_confirmed = True
                    print("Quit confirmed via gesture. Exiting...")
                    break
        else:
            # Reset quit hold timers when not holding fist or cooldown active
            if not quit_confirmation:
                quit_hold_start_time = 0.0
            else:
                # If confirmation was active but fist released, cancel confirmation
                if current_gesture != "Fist":
                    quit_confirmation = False
                    quit_confirm_start_time = 0.0
                    quit_cooldown = quit_cooldown_frames  # Start cooldown after cancelled attempt
        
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
        
        # Gesture Action Status
        if hand_detected and current_gesture in ["Thumbs Up", "Thumbs Down", "Peace Sign"]:
            # Show gesture hold progress (time-based percentage)
            if last_action_gesture is not None and gesture_hold_start_time > 0:
                current_time = time.time()
                hold_duration = current_time - gesture_hold_start_time
                hold_progress = min(hold_duration / gesture_hold_threshold, 1.0)
                progress_width = int(200 * hold_progress)
                cv2.rectangle(frame, (20, 300), (220, 320), (100, 100, 100), -1)
                cv2.rectangle(frame, (20, 300), (20 + progress_width, 320), (0, 255, 0), -1)
                cv2.putText(
                    frame,
                    f"HOLD: {int(hold_progress * 100)}%",
                    (20, 295),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
            
            # Show cooldown status
            if screenshot_cooldown > 0:
                cv2.putText(
                    frame,
                    f"Screenshot Cooldown: {screenshot_cooldown // 30 + 1}s",
                    (width - 280, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    1
                )
            if action_cooldown > 0:
                cv2.putText(
                    frame,
                    f"Action Cooldown: {action_cooldown // 30 + 1}s",
                    (width - 280, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 165, 255),
                    1
                )
        
        # Last Screenshot Trigger Display
        if last_screenshot_trigger and (frame_count - last_screenshot_frame) < screenshot_display_frames:
            cv2.putText(
                frame,
                f"LAST SCREENSHOT: {last_screenshot_trigger}",
                (20, 385),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
            cv2.putText(
                frame,
                f"Saved as: screenshot_{screenshot_counter:03d}_{last_screenshot_trigger.replace(' ', '')}_*.jpg",
                (20, 415),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )
        
        # Quit gesture progress indicator
        if hand_detected and current_gesture == "Fist" and quit_cooldown == 0:
            if not quit_confirmation:
                # Phase 1 progress (time-based)
                if quit_hold_start_time > 0:
                    current_time = time.time()
                    hold_duration = current_time - quit_hold_start_time
                    quit_progress = min(hold_duration / quit_hold_threshold, 1.0)
                    progress_width = int(200 * quit_progress)
                    cv2.rectangle(frame, (20, 340), (220, 360), (100, 100, 100), -1)
                    cv2.rectangle(frame, (20, 340), (20 + progress_width, 360), (0, 0, 255), -1)
                    cv2.putText(
                        frame,
                        f"QUIT HOLD: {int(quit_progress * 100)}%",
                        (20, 335),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1
                    )
            else:
                # Phase 2 confirmation progress (time-based)
                if quit_confirm_start_time > 0:
                    current_time = time.time()
                    confirm_duration = current_time - quit_confirm_start_time
                    confirm_progress = min(confirm_duration / quit_confirm_threshold, 1.0)
                    progress_width = int(200 * confirm_progress)
                    cv2.rectangle(frame, (20, 340), (220, 360), (100, 100, 100), -1)
                    cv2.rectangle(frame, (20, 340), (20 + progress_width, 360), (0, 255, 255), -1)
                    cv2.putText(
                        frame,
                        f"CONFIRM QUIT: {int(confirm_progress * 100)}%",
                        (20, 335),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1
                    )
                    # Big confirmation message in center with semi-transparent overlay
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (width // 2 - 250, height // 2 - 80), (width // 2 + 250, height // 2 + 80), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                    cv2.putText(
                        frame,
                        "HOLD FIST TO CONFIRM QUIT",
                        (width // 2 - 220, height // 2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 255),
                        3
                    )
                    cv2.putText(
                        frame,
                        "Release fist to cancel",
                        (width // 2 - 120, height // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )
        elif quit_cooldown > 0:
            cv2.putText(
                frame,
                f"Quit Cooldown: {quit_cooldown // 30 + 1}s",
                (20, 340),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                1
            )

        # Instructions at bottom
        cv2.putText(
            frame,
            "Move L/R/U/D: Auto-screenshot  |  Thumbs Up/Down, Peace: Actions (hold 0.5s)  |  Hold Fist 1.5s + 1s: Quit (No Keyboard)",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Capture pending movement screenshot AFTER UI is drawn (so saved frame includes landmarks, text, FPS)
        if pending_movement_screenshot and pending_movement_name:
            screenshot_counter += 1
            trigger_name = pending_movement_name
            take_screenshot(frame, screenshot_folder, trigger_name, screenshot_counter)
            last_screenshot_trigger = trigger_name
            last_screenshot_frame = frame_count
            screenshot_cooldown = screenshot_cooldown_frames
            pending_movement_screenshot = False
            pending_movement_name = None

        # Show frame
        cv2.imshow('Hand Movement Detector', frame)

        # Handle key presses (only for screenshot, quit is gesture-only)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            # Save screenshot with keyboard trigger
            screenshot_counter += 1
            trigger_name = "Keyboard"
            take_screenshot(frame, screenshot_folder, trigger_name, screenshot_counter)
            last_screenshot_trigger = trigger_name
            last_screenshot_frame = frame_count
            screenshot_cooldown = screenshot_cooldown_frames

        # Check if quit was confirmed via gesture
        if quit_confirmed:
            break

    cap.release()
    cv2.destroyAllWindows()
    hand_landmarker.close()
    print("Hand Movement Detector Stopped!")


if __name__ == "__main__":
    main()