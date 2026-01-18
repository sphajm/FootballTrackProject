import cv2
import numpy as np
import easyocr
from ultralytics import YOLO
from collections import deque, Counter


class FootballPlayerTracker:
    """
    A computer vision system to track a specific football player by shirt color and jersey number.
    """

    def __init__(self, target_color, target_number, confidence_threshold=0.5):
        """
        Initialize the tracker with target player characteristics.

        Args:
            target_color (str): Primary shirt color (e.g., "Red", "Blue", "Yellow")
            target_number (str): Jersey number as string (e.g., "10")
            confidence_threshold (float): Minimum detection confidence (0-1)
        """
        # Initialize YOLO model for person detection
        self.model = YOLO('yolov8x.pt')  # Use yolov8x for better accuracy

        # Initialize OCR reader
        self.reader = easyocr.Reader(['en'], gpu=True)

        # Target player attributes
        self.target_color = target_color.lower()
        self.target_number = str(target_number)
        self.confidence_threshold = confidence_threshold

        # Tracking state
        self.locked_track_id = None
        self.track_history = {}  # Store OCR history for each track_id
        self.color_history = {}  # Store color verification for each track_id

        # OCR noise reduction: store last N readings per track
        self.ocr_buffer_size = 5

        # Color definitions in HSV space
        self.color_ranges = self._define_color_ranges()

    def _define_color_ranges(self):
        """
        Define HSV ranges for common football shirt colors.
        Returns a dict mapping color names to (lower_hsv, upper_hsv) tuples.
        """
        return {
            'red': [(0, 100, 100), (10, 255, 255), (170, 100, 100), (180, 255, 255)],  # Red wraps around
            'blue': [(100, 100, 100), (130, 255, 255)],
            'green': [(40, 100, 100), (80, 255, 255)],
            'yellow': [(20, 100, 100), (40, 255, 255)],
            'white': [(0, 0, 200), (180, 30, 255)],
            'black': [(0, 0, 0), (180, 255, 50)],
            'orange': [(10, 100, 100), (20, 255, 255)],
            'purple': [(130, 100, 100), (160, 255, 255)],
        }

    def check_color_match(self, frame, bbox):
        """
        Check if the detected player's shirt matches the target color.

        Args:
            frame: BGR image
            bbox: Bounding box [x1, y1, x2, y2]

        Returns:
            bool: True if color matches, False otherwise
        """
        x1, y1, x2, y2 = map(int, bbox)

        # Crop the upper torso region (top 40% of bbox) for better shirt color detection
        height = y2 - y1
        torso_region = frame[y1:y1 + int(height * 0.4), x1:x2]

        if torso_region.size == 0:
            return False

        # Convert to HSV
        hsv = cv2.cvtColor(torso_region, cv2.COLOR_BGR2HSV)

        # Get color range for target color
        if self.target_color not in self.color_ranges:
            print(f"Warning: Color '{self.target_color}' not defined. Using red as default.")
            color_key = 'red'
        else:
            color_key = self.target_color

        color_range = self.color_ranges[color_key]

        # Create mask based on color range
        if color_key == 'red':  # Red requires two ranges
            mask1 = cv2.inRange(hsv, np.array(color_range[0]), np.array(color_range[1]))
            mask2 = cv2.inRange(hsv, np.array(color_range[2]), np.array(color_range[3]))
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, np.array(color_range[0]), np.array(color_range[1]))

        # Calculate percentage of pixels matching the color
        color_percentage = (cv2.countNonZero(mask) / mask.size) * 100

        # Threshold: at least 15% of torso region should match target color
        return color_percentage > 15

    def extract_jersey_number(self, frame, bbox, track_id):
        """
        Extract jersey number from player's bounding box using OCR.
        Implements noise reduction through temporal filtering.

        Args:
            frame: BGR image
            bbox: Bounding box [x1, y1, x2, y2]
            track_id: Unique tracker ID

        Returns:
            str or None: Detected number or None if unclear
        """
        x1, y1, x2, y2 = map(int, bbox)

        # Crop torso region for jersey number (middle 50% vertically, full width)
        height = y2 - y1
        jersey_crop = frame[y1 + int(height * 0.2):y1 + int(height * 0.7), x1:x2]

        if jersey_crop.size == 0:
            return None

        # Preprocessing for better OCR
        # 1. Resize for better OCR accuracy
        jersey_crop = cv2.resize(jersey_crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        # 2. Convert to grayscale
        gray = cv2.cvtColor(jersey_crop, cv2.COLOR_BGR2GRAY)

        # 3. Adaptive thresholding to handle lighting variations
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)

        # 4. Denoise
        denoised = cv2.fastNlMeansDenoising(thresh, h=10)

        # Run OCR
        results = self.reader.readtext(denoised, allowlist='0123456789')

        # Extract only numeric detections
        detected_numbers = []
        for (bbox_ocr, text, prob) in results:
            # Filter: confidence > 0.3, length 1-2 digits
            if prob > 0.3 and len(text) <= 2 and text.isdigit():
                detected_numbers.append(text)

        if not detected_numbers:
            return None

        # Initialize tracking buffer for this track_id
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=self.ocr_buffer_size)

        # Add detection to history
        self.track_history[track_id].append(detected_numbers[0])

        # Use majority voting to reduce OCR noise
        if len(self.track_history[track_id]) >= 3:
            counter = Counter(self.track_history[track_id])
            most_common = counter.most_common(1)[0]
            # Return only if the number appears in at least 50% of recent frames
            if most_common[1] >= len(self.track_history[track_id]) * 0.5:
                return most_common[0]

        return None

    def process_video(self, input_path, output_path, show_preview=True):
        """
        Process video and track the target player.

        Args:
            input_path (str): Path to input video
            output_path (str): Path to save output video
            show_preview (bool): If True, displays video in real-time window
        """
        cap = cv2.VideoCapture(input_path)

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0

        print(f"Processing video: {input_path}")
        print(f"Target: {self.target_color.capitalize()} #{self.target_number}")
        print("-" * 50)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Run YOLO detection with tracking
            results = self.model.track(frame, persist=True, classes=[0],  # class 0 = person
                                       conf=self.confidence_threshold, verbose=False)

            target_found = False

            if results[0].boxes.id is not None:
                # Extract detections
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                confidences = results[0].boxes.conf.cpu().numpy()

                for box, track_id, conf in zip(boxes, track_ids, confidences):
                    # If we've locked onto a player, only track that ID
                    if self.locked_track_id is not None:
                        if track_id == self.locked_track_id:
                            # Draw bounding box for locked player
                            x1, y1, x2, y2 = map(int, box)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                            cv2.putText(frame, f"Player #{self.target_number}",
                                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.9, (0, 255, 0), 2)
                            target_found = True
                            break
                        continue

                    # Try to identify the target player
                    # Step 1: Check color match
                    if not self.check_color_match(frame, box):
                        continue

                    # Step 2: Check jersey number
                    detected_number = self.extract_jersey_number(frame, box, track_id)

                    if detected_number == self.target_number:
                        # Lock onto this player
                        self.locked_track_id = track_id
                        print(f"Frame {frame_count}: Target player locked! (Track ID: {track_id})")

                        # Draw bounding box
                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.putText(frame, f"Player #{self.target_number}",
                                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9, (0, 255, 0), 2)
                        target_found = True
                        break

            # If locked player was not found in this frame, unlock
            if self.locked_track_id is not None and not target_found:
                print(f"Frame {frame_count}: Target player lost. Unlocking...")
                self.locked_track_id = None

            # Display status on frame
            status = "TRACKING" if self.locked_track_id else "SEARCHING"
            color = (0, 255, 0) if self.locked_track_id else (0, 0, 255)
            cv2.putText(frame, f"Status: {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            # Show preview window if enabled
            if show_preview:
                # Resize for display if frame is too large
                display_frame = frame.copy()
                display_height = 720
                aspect_ratio = width / height
                display_width = int(display_height * aspect_ratio)
                display_frame = cv2.resize(display_frame, (display_width, display_height))

                cv2.imshow('Player Tracker - Press Q to quit', display_frame)

                # Press 'q' to quit, 'p' to pause
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\nStopping processing...")
                    break
                elif key == ord('p'):
                    print("Paused. Press any key to continue...")
                    cv2.waitKey(0)

            # Write frame
            out.write(frame)

            # Progress indicator
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames...")

        # Cleanup
        cap.release()
        out.release()
        cv2.destroyAllWindows()  # Close preview window
        print(f"\nProcessing complete! Output saved to: {output_path}")


# Usage Example
if __name__ == "__main__":
    # User inputs
    TARGET_COLOR = "Red"  # Primary shirt color
    TARGET_NUMBER = "10"  # Jersey number

    # Initialize tracker
    tracker = FootballPlayerTracker(
        target_color=TARGET_COLOR,
        target_number=TARGET_NUMBER,
        confidence_threshold=0.5
    )

    # Process video with live preview
    tracker.process_video(
        input_path="football_match.mp4",
        output_path="tracked_output.mp4",
        show_preview=True  # Set to False to disable preview
    )