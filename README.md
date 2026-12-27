# Ejection fraction estimator

Upload an echocardiogram video and get the predicted ejection fraction (EF). For research and education only.

1. Put `r3d18_T64_P2_best.pt` and `cardiomamba_v2_T64_P2_best.pt` (Google Drive: `echonet_project/checkpoints`) in the
   `models` folder. The app works with either one, and can average both.
2. In a terminal opened in this folder:

   Windows

       python -m venv .venv
       .venv\Scripts\python -m pip install -r requirements.txt
       .venv\Scripts\python app.py

   Mac or Linux

       python3 -m venv .venv
       .venv/bin/python -m pip install -r requirements.txt
       .venv/bin/python app.py

3. Open http://127.0.0.1:7860

The model was trained on EchoNet-Dynamic: apical four-chamber view, greyscale, 112x112 pixels. It uses the first 128
frames of a video. For EchoNet-Dynamic test videos the app also shows the expert measurement. Accuracy on other
videos has not been tested.
