# Gesture-Controlled YouTube

A real-time gesture recognition system that allows you to control YouTube videos using hand gestures detected through your webcam.

## Features

✅ **Hand Motion Tracking** - Detect hand movement in real-time using OpenCV
✅ **Gesture Recognition**:
  - 👆 **Swipe Right** → Next Video (Shift+N)
  - 👆 **Swipe Left** → Previous Video (Shift+P)
  - ✋ **Open Palm** → Play/Pause (Space)
✅ **Live Webcam Display** with hand tracking visualization
✅ **Skin Detection** using HSV color space for robust hand detection

## Requirements

- Python 3.8+
- Webcam
- YouTube in a browser

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Rithish4610/gesture-controlled-youtube.git
cd gesture-controlled-youtube
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # macOS/Linux
```

3. Install dependencies:
```bash
pip install opencv-python pyautogui
```

## Usage

1. Open YouTube in your browser and play a video
2. Run the gesture control script:
```bash
python youtube_gesture_final.py
```

3. Use hand gestures in front of your webcam:
   - **Swipe your hand to the right** → Go to next video
   - **Swipe your hand to the left** → Go to previous video
   - **Raise your open palm** → Play/Pause

4. Press 'Q' in the video window to quit

## How It Works

The application uses:
- **OpenCV** for webcam capture and image processing
- **HSV Color Space** for skin detection (more robust than RGB)
- **Contour Analysis** for hand detection
- **Motion Tracking** to detect swipe gestures
- **PyAutoGUI** to send keyboard commands to YouTube

## Files

- `youtube_gesture_final.py` - Main gesture control application (recommended)
- `gesture_motion_tracker.py` - Alternative implementation
- `hand_landmarker.task` - MediaPipe hand detection model
- Various development versions for reference

## Troubleshooting

**Gestures not detected:**
- Ensure adequate lighting
- Keep hand clearly visible in the webcam
- Adjust gesture thresholds in the script if needed

**Keyboard commands not working:**
- Ensure YouTube tab is in focus
- Check that PyAutoGUI has permission to simulate keyboard input

## License

MIT License - See LICENSE file for details

## Contributing

Feel free to fork and submit pull requests for improvements!
