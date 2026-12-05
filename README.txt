Live Facial Expression Recognition
ECS 174 Final Project
Doğa Müjde, Paul Boyko, and Xunye Nian

Run the demo
1. Extract the ZIP and open a terminal in the code folder.
2. Install the dependencies:
   python -m pip install torch torchvision opencv-python numpy matplotlib
3. Start the webcam demo:
   python mood_demo.py

To use a recorded video, pass its path:
   python mood_demo.py "path/to/video.mp4"

What to expect
Allow camera access if prompted. A box and an expression label appear for
each detected face. For the first few seconds, ResNet predicts from individual
frames. Once the program has collected 16 samples for a face, the GRU uses
that sequence to predict its expression.

Press Q while the video window is active to end the demo. If the program
collected at least five predictions for a face, it includes that face in the
session summary. The summary is saved as mood_summary.png in the code folder.

Required model files
Keep these files in the same folder as mood_demo.py:
   resnet18_fer.pt
   frame_gru.pt
   face_detection_yunet_2023mar.onnx

The demo loads the saved weights at startup. You can run it directly without
running the training notebooks. If the program prints “using resnet only,”
check that frame_gru.pt is in the code folder.
