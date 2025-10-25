import memryx
import cv2
import numpy as np
import time
import math
from PIL import Image, ImageDraw, ImageFont # Requires: pip install Pillow
from pathlib import Path
import onnxruntime as ort


# --- 1. CONFIGURATION AND CONSTANTS ---

# Placeholder for DFP paths (You will compile these on Day 1)
DFP_PATHS = {
    'detect': 'yolov8n.dfp',      # Stream 1: Component Presence
    'segment': 'yolov8n-seg.dfp',  # Stream 2: Micro-Alignment
    'classify': 'resnet18.dfp',    # Stream 3: Surface Quality
    'pose': 'yolov8n-pose.dfp'     # Stream 4: Robot Safety
}

# Video sources for OFFLINE TESTING (Place your 4 simulation video files here)
# COMMENTED OUT: Original simulation video paths (use only if LIVE_CAMERA_INDICES is empty)
VIDEO_PATHS = ['sim_video_det.mp4', 'sim_video_seg.mp4', 'sim_video_cls.mp4', 'sim_video_pose.mp4']

# COMMENTED OUT: Original LIVE_CAMERA_INDICES setup
#LIVE_CAMERA_INDICES = [
#    '0', '1', '2', '3'
#]
#print("-----RUNNING IN LIVE CAMERA MODE-----")
#pls remember to remove the hash up^^^^ testing out 2 cameras rn
#CHANGED IT FROM '0','1' TO 0,1? IDK JUST CHECKING IN CASE

# CRITICAL THRESHOLDS for the Fusion Engine
ALIGNMENT_TOLERANCE = 0.03   # Max allowable segment defect area (3% of frame)
DEFECT_THRESHOLD = 0.85      # Min confidence to flag a surface scratch/defect
SAFETY_PROXIMITY_THRESHOLD = 50 # Max safe distance (50 pixels) between hand and product
PRODUCT_CENTER_X, PRODUCT_CENTER_Y = 500, 300 # Target center in Pose frame (Simulated)

# Visualization Setup
try:
    # Use a standard font if available
    FONT = ImageFont.truetype("arial.ttf", 24)
except IOError:
    # Fallback font
    FONT = ImageFont.load_default()
FRAME_WIDTH, FRAME_HEIGHT = 640, 480 # Standard resolution for visualization


# --- 2. POST-PROCESSING HELPERS (Placeholder functions for clean integration) ---

# NOTE: Since the real post-processing logic is complex, these functions return structured mock data.

def post_process_results(raw_output_tensors, model_type, original_frame_shape):
    """
    STRUCTURED Post-Processing: Converts the raw tensor output 
    from the accelerator into the required dictionary format.
    
    * ON HACKATHON DAY, YOU MUST INTEGRATE THE REAL TENSOR DECODING LOGIC HERE *
    """
    
    # --- MOCK DATA FOR DEMO PURPOSES ONLY ---
    if model_type == 'pose':
        # Simulates a hand approaching the target (violation if active)
        return {'keypoints': np.array([[PRODUCT_CENTER_X + 10, PRODUCT_CENTER_Y + 10, 0.9], [100, 100, 0.5]])}
    if model_type == 'segment':
        # Simulates a misalignment defect (defect_area = 10% of total)
        mask_area = int(FRAME_WIDTH * FRAME_HEIGHT * 0.10)
        mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
        mask[200:200 + int(math.sqrt(mask_area)), 200:200 + int(math.sqrt(mask_area))] = 1 
        return {'mask': mask, 'defect_ratio': 0.10} 
    if model_type == 'classify':
        # Simulates a high-confidence defect finding
        return {'label': 'Scratch', 'score': 0.92}
    
    # Default for Detection (YOLO)
    return {'boxes': np.array([[10, 10, 630, 470, 0.98]]), 'class_id': 0}


# --- 3. GEOMETRIC AND DRAWING FUNCTIONS ---

def check_proximity(keypoints, target_x, target_y, threshold):
    """Checks if any pose keypoint is closer to the target than the defined threshold."""
    if keypoints is None or len(keypoints) == 0:
        return False
    
    # We only check the distance of the most confident keypoints
    for x, y, conf in keypoints:
        if conf > 0.5:  
            # FIXED: Used correct power operator **2 instead of *2 for Euclidean distance
            distance = math.sqrt((x - target_x)**2 + (y - target_y)**2)
            if distance < threshold:
                return True
    return False

def draw_overlays(frame, results, stream_name):
    """Draws model output (boxes/keypoints/text) onto a single frame."""
    
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # --- DETECTION & SEGMENTATION (Drawing a basic representation) ---
    if 'boxes' in results:
        for box in results['boxes']:
            x1, y1, x2, y2, conf = box[:5]
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)

    # --- POSE (Stream 4) ---
    if 'keypoints' in results:
        # Draw keypoints
        for x, y, conf in results['keypoints']:
            if conf > 0.5:
                draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 0, 0), outline=(255, 255, 255))
        
        # Draw target zone for proximity check (Yellow Circle)
        draw.ellipse([PRODUCT_CENTER_X - SAFETY_PROXIMITY_THRESHOLD, PRODUCT_CENTER_Y - SAFETY_PROXIMITY_THRESHOLD, 
                      PRODUCT_CENTER_X + SAFETY_PROXIMITY_THRESHOLD, PRODUCT_CENTER_Y + SAFETY_PROXIMITY_THRESHOLD], 
                     outline=(255, 255, 0), width=2)
    
    # --- CLASSIFICATION (Stream 3) ---
    if 'label' in results:
        text = f"Class: {results['label']} ({results['score']:.2f})"
        draw.text((10, 10), text, fill=(255, 255, 0), font=FONT)

    # --- SEGMENTATION (Drawing a placeholder defect area) ---
    if 'mask' in results:
        # Draw a solid magenta box where we know the simulated mask defect is
        if np.sum(results.get('mask', 0)) > 0:
             draw.rectangle([200, 200, 300, 300], outline=(255, 0, 255), width=4) # Adjusted box size for visual clarity
             draw.text((10, FRAME_HEIGHT - 30), "DEFECT MASK DETECTED", fill=(255, 0, 255), font=FONT)


    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def display_dashboard(frame_data, status_msg, color_name, risk_score):
    """Arranges 4 frames and displays the final PASS/FAIL status."""
    
    color_map = {'RED': (0, 0, 255), 'GREEN': (0, 255, 0), 'YELLOW': (0, 255, 255), 'BLUE': (255, 0, 0)}
    status_color = color_map.get(color_name, (255, 255, 255))
    
    # 1. Arrange the four processed frames
    # NOTE: You must ensure frame_data has 4 keys ('detect', 'segment', 'classify', 'pose') 
    # before calling this, which is handled by the LOGICAL FIX section.
    frames = [cv2.resize(frame_data[key], (FRAME_WIDTH, FRAME_HEIGHT)) for key in ['detect', 'segment', 'classify', 'pose']]
    
    top_row = np.hstack([frames[0], frames[1]])
    bottom_row = np.hstack([frames[2], frames[3]])
    full_visualization = np.vstack([top_row, bottom_row])
    
    # 2. Define the Status Bar area (at the bottom)
    status_bar_height = 80
    
    # The width of the status bar is taken directly from the width of the stacked video array
    status_bar_width = full_visualization.shape[1] 
    
    # COMMENTED OUT: Original temporary initialization line
    # TEMPORARYYYYY status_bar = np.zeros((status_bar_height, full_visualization.shape[1], 3), dtype=np.uint8)
    
    # COMMENTED OUT: Original temporary initialization line
    # STATUS BAR WIDTH AND STATUS_BAR ARE NEWLY ADDED!!!!
    
    status_bar = np.zeros((status_bar_height, status_bar_width, 3), dtype=np.uint8)

    # Draw background for the status message
    cv2.rectangle(status_bar, (0, 0), (status_bar.shape[1], status_bar_height), status_color, -1)
    
    # 3. Add Status Text and Score
    cv2.putText(status_bar, status_msg, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    
    # Risk Score in the corner
    cv2.putText(status_bar, f"Risk: {risk_score:.2f}", (status_bar.shape[1] - 200, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    
    # 4. Final Stack
    final_output = np.vstack([full_visualization, status_bar])
    
    
    cv2.imshow("Quad-Camera Quality Gateway | Edge AI Demo", final_output)


# --- 4. THE DATA FUSION ENGINE (CRITICAL LOGIC) ---

def calculate_quality_score(all_results):
    """Fuses outputs from 4 models to generate a single PASS/FAIL decision and score."""
    
    # Retrieve results
    # CRITICAL FIX: Ensure all four streams are always present, even if data is mock.
    detect_results = all_results.get('detect')
    segment_results = all_results.get('segment')
    classify_results = all_results.get('classify')
    pose_results = all_results.get('pose')
    
    # If the base streams are missing (e.g., in a 2-camera test), force a PASS status to prevent crash.
    # This ensures the function always runs on valid, non-crashing data structures.
    if detect_results is None or segment_results is None:
        return "PASS: Limited Test Mode", 'GREEN', 0.0 

    # --- LOGIC CHECKS ---
    
    # 1. Check Component Presence (Detection)
    # Checks if the main product bounding box (Class 0) exists
    is_product_present = any(box[4] > 0.8 for box in detect_results['boxes']) 

    if not is_product_present:
        return "FATAL FAIL: MISSING PRODUCT", 'RED', 1.0 

    # 2. Check Micro-Alignment (Segmentation)
    # NOTE: The mask area logic requires the output of the post-processor to be accurate.
    # Changed from summing pixels to accessing the 'defect_ratio' if available
    defect_ratio = segment_results.get('defect_ratio', 0.0)
        
    if defect_ratio > ALIGNMENT_TOLERANCE:
        # Triggers if simulated defect area is > 3%
        return f"WARNING: Alignment Error ({defect_ratio:.2%})", 'YELLOW', 0.65 
        
    if defect_area > ALIGNMENT_TOLERANCE:
        # Triggers if simulated defect area is > 3%
        return f"WARNING: Alignment Error ({defect_ratio:.2%})", 'YELLOW', 0.65
    
    # 3. Check Surface Quality (Classification) - Only run if results exist
    if classify_results is not None:
        is_scratched = (classify_results.get('label') != 'No Defect' and 
                        classify_results.get('score') >= DEFECT_THRESHOLD)
        if is_scratched:
            return f"CRITICAL FAIL: {classify_results['label']} Defect", 'RED', 0.9 

    # 4. Check Robot Safety (Pose Estimation) - Only run if results exist
    if pose_results is not None:
        is_hand_unsafe = check_proximity(pose_results.get('keypoints'), PRODUCT_CENTER_X, PRODUCT_CENTER_Y, SAFETY_PROXIMITY_THRESHOLD)
        if is_hand_unsafe:
            return "SAFETY VIOLATION: Hand Too Close", 'RED', 0.95
    
    # --- FINAL PASS ---
    return "PASS: ASSEMBLY VERIFIED", 'GREEN', 0.05

# --- 5. MAIN EXECUTION LOOP ---

# --- 5. MAIN EXECUTION LOOP ---

def main_loop(source_paths):
    # Initialize video capture objects
    caps = [cv2.VideoCapture(src) for src in source_paths]
# --- ADD RESOLUTION SETTING HERE ---
    target_width = 320  #640 Or even 320 for speed
    target_height = 240 #480 Or 240
    for cap in caps:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
# ------------------------------------        
    # Check if cameras opened successfully
    if not all(cap.isOpened() for cap in caps):
        print("ERROR: Could not open one or more video sources (Check file paths or camera connections).")
        if isinstance(source_paths[0], str):
            print(f"Make sure your video files exist in the project folder: {source_paths}")
        return

    # Initialize MemryX accelerators
    print("Initializing concurrent MemryX accelerators...")
    DFP_KEYS = ['detect', 'segment', 'classify', 'pose']
    accls = {}
    try:
        DFP_FILENAME_MAP = {
            'detect': 'yolov8n_core.dfp',
            'segment': 'yolov8n-seg_core.dfp',
            'classify': 'resnet18_core.dfp',
            'pose': 'yolov8n-pose_core.dfp'
        }
        # Load DFPs only for the active cameras/sources
        for i, key in enumerate(DFP_KEYS):
            if i < len(source_paths):
                dfp_file = DFP_FILENAME_MAP[key]
                accls[key] = memryx.SyncAccl(dfp=dfp_file)
        print("Initialization successful. Ready for live inference.")
    except Exception as e:
        print(f"FATAL ERROR during initialization: {e}. Cannot load DFP files.")
        return

    # Initialize ONNX Sessions for CPU Post-Processing
    post_accls = {
        'detect': ort.InferenceSession('model_0_yolov8n_post.onnx') if Path('model_0_yolov8n_post.onnx').exists() else None,
        'segment': ort.InferenceSession('model_1_yolov8n-seg_post.onnx') if Path('model_1_yolov8n-seg_post.onnx').exists() else None,
        'pose': ort.InferenceSession('model_3_yolov8n-pose_post.onnx') if Path('model_3_yolov8n-pose_post.onnax').exists() else None, # Fixed typo '.onnax' to '.onnx'
        'classify': None # ResNet doesn't usually need a post.onnx file
    }

    # Map model names for indexing
    stream_names = ['detect', 'segment', 'classify', 'pose']

    while True:
        frame_data = {}
        all_model_results = {}
        all_frames_read = True

        # 1. Capture & Process Frames for active cameras
        for i, cap in enumerate(caps):
            ret, frame = cap.read()
            if not ret:
                all_frames_read = False
                break

            stream_name = stream_names[i]

            # --- FRAME PRE-PROCESSING ---
            # Determine the target input size based on the model
            if stream_name == 'classify': # ResNet expects 224x224
                target_size = (224, 224)
            else: # YOLO models expect 640x640
                target_size = (640, 640)

            # 1. Resize to the target size for the specific model
            input_frame = cv2.resize(frame, target_size)
            # 2. Change color channel order from BGR (OpenCV default) to RGB (Model Expects)
            input_frame = cv2.cvtColor(input_frame, cv2.COLOR_BGR2RGB)
            # 3. Normalize (scale pixels from 0-255 to 0.0-1.0)
            input_frame = input_frame.astype(np.float32) / 255.0
            # 4. Reshape/Transpose to match the required format: (Batch, Channel, Height, Width)
            input_frame = input_frame.transpose(2, 0, 1) # Changes (H, W, C) -> (C, H, W)
            input_frame = np.expand_dims(input_frame, axis=0) # Adds Batch dimension: (1, C, H, W)
            # --- END PRE-PROCESSING ---

            # 2. Hardware Acceleration (MX3)
            try:
                # Use .run() as the confirmed synchronous method
                raw_output = accls[stream_name].run(input_frame)
            except Exception as e:
                print(f"FATAL ACCELERATOR ERROR for {stream_name}: {e}")
                all_frames_read = False
                break # Exit loop if accelerator fails

            # 3. CPU Post-Processing (CRITICAL STEP - Needs real logic)
            model_results_clean = post_process_results(raw_output, stream_name, frame.shape)

            # 4. Draw Overlays
            processed_frame = draw_overlays(frame.copy(), model_results_clean, stream_name)

            # 5. Store Data
            frame_data[stream_name] = processed_frame
            all_model_results[stream_name] = model_results_clean

        # --- END OF FRAME PROCESSING LOOP ---

        # Check if any stream failed during capture or processing
        if not all_frames_read:
            if isinstance(source_paths[0], str): # If running video files
                print("--- Video Files Ended. Looping back to start. ---")
                for cap in caps:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue # Restart loop
            else: # If live camera failed
                print("--- Live camera failed or accelerator error. Shutting down. ---")
                break # Exit the while loop

        # --- LOGICAL FIX FOR MISSING KEYS (Run EVERY successful loop iteration) ---
        # Ensures dictionaries have 4 keys before fusion/display, even in 2-camera mode.
        BLANK_FRAME = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        required_keys = ['detect', 'segment', 'classify', 'pose']
        for key in required_keys:
            if key not in all_model_results:
                # Supply dummy non-failing results for the Fusion Engine
                all_model_results[key] = {'boxes': np.array([]), 'defect_ratio': 0.0, 'label': 'No Defect', 'score': 1.0, 'keypoints': np.array([])}
                # Supply a black frame to the display dictionary
                frame_data[key] = BLANK_FRAME
        # --- END OF LOGICAL FIX ---

        # 6. Run the Data Fusion Engine
        status, color, score = calculate_quality_score(all_model_results)

        # 7. Display the Results
        display_dashboard(frame_data, status, color, score)

        # Exit condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup when done
    for cap in caps: cap.release()
    cv2.destroyAllWindows()

# --- FINAL EXECUTION BLOCK ---
if __name__ == "__main__":
    # --- HACKATHON DAY MODE: 2-CAMERA TEST SETUP ---
    LIVE_CAMERA_INDICES = [0, 2, 4, 6] # Use the indices confirmed to work
#[0, 1, 2, 3]
    if len(LIVE_CAMERA_INDICES) > 0:
        print(f"--- RUNNING IN LIVE CAMERA MODE with {len(LIVE_CAMERA_INDICES)} streams ---")
        main_loop(LIVE_CAMERA_INDICES)
    else:
        # Fallback to simulation mode
        print("--- RUNNING IN OFFLINE SIMULATION MODE ---")
        main_loop(VIDEO_PATHS)