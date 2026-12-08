# Eye Contact Correction Using Deep Learning

## About the Project
Eye Contact Correction is a deep learning project that aims to correct eye gaze so that a person appears to look toward the camera during video calls, live demos, and online interviews. The project includes a **1-channel grayscale ECC-Net-inspired model** along with a **Flask real-time web interface** that streams side-by-side raw and gaze-corrected output (`RAW` vs. `CORRECTED`), supports adjustable correction strength, and provides still-photo testing.

## Technologies Used
- **Python**
- **PyTorch** (`ECCNet` model architecture, training, and inference)
- **Flask** (Web application, split-screen video streaming, and control endpoints)
- **MediaPipe** (Face landmark & eye-region detection via `face_landmarker.task`)
- **OpenCV** (Webcam capture, preprocessing, warping, and image rendering)
- **NumPy** (Array operations and synthetic dataset handling)
- **Cloudflare Tunnel (`cloudflared`)** (Optional temporary public URLs for live demos)

## Dataset
A synthetic eye-image dataset is used for training and experimentation:
- **Total images:** 129,285
- **Image dimensions:** 36 × 60 pixels
- **Image type:** Grayscale (1-channel pipeline)
- **Metadata:** Gaze-angle and head-pose metadata are available alongside eye images.

### Dataset Files
- `dataset_x_img.npy` – Eye images
- `dataset_y_gaze_angles.npy` – Gaze angles
- `dataset_x_head_angles.npy` – Head-pose angles
- `dataset_names.npy` – Image identifiers

## Model Architecture
- The model takes a **1-channel grayscale eye image** and **target gaze angles** as input.
- A predicted **vector field** performs spatial image warping to redirect the gaze toward the camera, while a **brightness map** adjusts illumination and appearance consistency.

## Project Structure
```text
EyeContactCorrection/
├── app.py                  # Flask server, video stream route, and UI endpoints
├── inference_engine.py     # Landmark detection, preprocessing, warping, and model inference
├── templates/
│   └── index.html          # Split-screen web UI (RAW vs. CORRECTED), strength slider, and still test
├── src/
│   ├── ecc_net.py          # ECCNet model definition (1-channel grayscale pipeline)
│   ├── warping.py          # Gaze warping and synthesis utilities
│   ├── losses.py           # Training loss functions
│   ├── train.py            # Model training script
│   └── evaluate_model.py   # Model evaluation utilities
├── evaluate_eccnet.py      # Standalone evaluation script
├── diagnose_gaze_shift.py  # Gaze-shift diagnostic helper
└── models/
    └── face_landmarker.task
```

## Work Completed & Current Status
- Prepared and verified the synthetic dataset (`129,285` grayscale eye images of `36 × 60` pixels) and generated input-target training pairs.
- Built and updated the **1-channel grayscale ECC-Net-inspired model**, warping module, loss functions, and evaluation scripts.
- Trained an initial model checkpoint (`eccnet_phase3_best.pth`, kept locally) and performed diagnostic and evaluation checks (`evaluate_eccnet.py`, `diagnose_gaze_shift.py`).
- Integrated real-time webcam inference and still-image testing into a **Flask web application** (`app.py`, `inference_engine.py`, `templates/index.html`) with live split-screen comparison and Cloudflare Quick Tunnel demo support.
- **Current Status:** The end-to-end real-time pipeline is functional, while the visual quality, sharpness, and generalization of the corrected eye output are still actively evolving through further training and refinement.

## Local Setup & Run
1. Clone the repository and enter the project directory:
   ```cmd
   git clone https://github.com/AnuSingh12/EyeContactCorrection.git
   cd EyeContactCorrection
   ```
2. Create and activate a virtual environment:
   ```cmd
   python -m venv venv
   venv\Scripts\activate.bat
   ```
3. Install dependencies:
   ```cmd
   pip install flask torch opencv-python mediapipe numpy
   ```
4. Ensure `models/face_landmarker.task` is present and place your trained weights (such as `eccnet_phase3_best.pth`) inside `models/`, then start the Flask app:
   ```cmd
   python app.py
   ```
5. Open `[http://127.0.0.1:5000](http://127.0.0.1:5000)` in your browser to view the live split-screen stream, adjust correction strength, or test a still photo.

### Optional Temporary Public Demo (`cloudflared`)
While `python app.py` is running in one terminal, run a Cloudflare Quick Tunnel in a second terminal to share a temporary `https://*.trycloudflare.com` demo URL:
```cmd
"C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:5000
```
Press `Ctrl + C` in both terminals once the live demo finishes.

## Future Work & Planned Enhancements
- **Further Model Training:** Continue training the model across additional epochs with refined loss weighting and hyperparameter tuning to improve gaze redirection accuracy and natural eye appearance.
- **Warping & Preprocessing Refinement:** Improve eye-crop alignment, landmark stability, brightness-map blending, and boundary smoothness to minimize visual artifacts.
- **Real-World & Natural Eye Evaluation:** Validate and fine-tune the model on natural webcam eye images across varied lighting conditions, head poses, and eyewear.
- **Real-Time Inference & Streaming Optimization:** Reduce per-frame inference latency and optimize video streaming throughput for smoother real-time video call performance.

## Research Reference
- *Eye Contact Correction using Deep Neural Networks*, WACV 2020.
- This project is an ECC-Net-inspired implementation built for learning, experimentation, and iterative research.
