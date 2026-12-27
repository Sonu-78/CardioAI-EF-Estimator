# CardioAI: Ejection Fraction Estimator

CardioAI estimates the left ventricular **ejection fraction (EF)** from a heart ultrasound (echocardiogram) video. You upload a video in a web page, and two deep learning models predict the EF and show whether it is normal, mildly reduced or reduced.

> **For research and education only.** This is not a medical device and must not be used for diagnosis or treatment.

## Contents

- [Summary](#summary)
- [What the app does](#what-the-app-does)
- [Tools and technologies](#tools-and-technologies)
- [Models](#models)
- [Results](#results)
- [Dataset](#dataset)
- [How it works](#how-it-works)
- [Project files](#project-files)
- [Run it on your own computer](#run-it-on-your-own-computer)
- [Run it on GitHub (Codespaces)](#run-it-on-github-codespaces)
- [Try it with a video](#try-it-with-a-video)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [References](#references)
- [Author](#author)

## Summary

**Problem.** EF is the percentage of blood the left ventricle pumps out with each beat. It is a key measure of heart function, but measuring it by hand takes time and varies between readers.

**Approach.** This project compares two video models trained on the EchoNet-Dynamic dataset:

- **R3D-18**, a standard 3D convolutional network
- **CardioMamba v2**, the proposed model, which adds Mamba state-space layers and attention to an R3D-18 backbone

**Result.** On 1,277 test videos, both models had an average error of about 4.1 EF points when given 64-frame clips. CardioMamba v2 matched R3D-18 overall but did not beat it. In an exploratory analysis, it had a lower error in patients with EF below 40%. Averaging the two models gave the lowest error, 3.95 points.

## What the app does

- Accepts AVI, MP4, MOV and MKV videos
- Predicts EF with CardioMamba v2, R3D-18 or the average of both
- Shows the EF category and a likely range
- Plays a preview of the video
- Warns about short, colour or unusually sized videos, and when the two models disagree
- Runs on a normal laptop, with no graphics card needed

| EF | Category |
|---|---|
| 50% or above | Normal range |
| 40 to 49% | Mildly reduced |
| Below 40% | Reduced |

## Tools and technologies

**Languages**

| Language | Used for |
|---|---|
| Python | Models, training, evaluation and the app |
| HTML and CSS | Layout and styling of the results in the app |

**Libraries used by the app**

| Library | Used for |
|---|---|
| PyTorch | Building and running the models |
| Torchvision | The R3D-18 network |
| Gradio | The web interface |
| OpenCV | Reading and resizing video frames |
| NumPy | Number and array processing |
| Pillow | The animated video preview |

**Libraries used for training and evaluation**

| Library | Used for |
|---|---|
| pandas | Labels and results tables |
| SciPy | Statistical tests |
| scikit-learn | AUC and classification measures |
| Matplotlib | Plots |
| tqdm | Progress bars |

**Platforms and tools**

| Tool | Used for |
|---|---|
| Google Colab (Tesla T4 GPU) | Training and testing the models |
| Google Drive | Storing checkpoints and results |
| Visual Studio Code | Development |
| Git and GitHub | Version control and sharing |
| GitHub Codespaces | Running the app in the cloud |

**Techniques:** transfer learning, 3D convolutions, selective state-space models (Mamba), attention pooling, multi-task learning, mixed-precision training, bootstrap confidence intervals and the Wilcoxon signed-rank test.

## Models

| | R3D-18 | CardioMamba v2 (proposed) |
|---|---|---|
| Type | 3D convolutional network | R3D-18 backbone with Mamba and attention layers |
| Pretrained on | Kinetics-400 | Kinetics-400 (backbone) |
| Parameters | 33.1 million | 35.1 million |
| Input | 64 greyscale frames, 112 x 112 | 64 greyscale frames, 112 x 112 |
| Predicts | EF | EF, plus heart volumes (ESV and EDV) during training |
| Model file | `r3d18_T64_P2_best.pt` | `cardiomamba_v2_T64_P2_best.pt` |

**How CardioMamba v2 works**

1. The R3D-18 backbone extracts features of the heart's shape and movement.
2. Spatial attention weights the most useful areas of each time step.
3. Two bidirectional Mamba layers follow the movement forwards and backwards over 32 time steps.
4. Temporal attention combines the time steps into one summary of the video.
5. A final layer predicts EF.

The Mamba block is written in plain PyTorch, so it needs no special graphics card software.

**Training settings**

| Setting | Value |
|---|---|
| Epochs | 20, keeping the one with the lowest validation error |
| Batch size | 8 |
| Optimizer | AdamW, weight decay 0.0001 |
| Learning rate | 0.0001, and 0.0005 for the new CardioMamba layers |
| Schedule | Cosine decay |
| Loss | Mean squared error on EF, plus a volume loss for CardioMamba v2 |
| Augmentation | Random clip start and small random shifts |

## Results

Results on the 1,277 videos of the official test set, using one clip per video:

| Model | MAE | RMSE | R² | AUC (EF < 50%) |
|---|---|---|---|---|
| R3D-18, 32 frames | 4.36 | 5.87 | 0.770 | 0.951 |
| CardioMamba v1, 32 frames | 4.64 | 6.18 | 0.745 | 0.945 |
| R3D-18, 64 frames | 4.14 | 5.57 | 0.792 | 0.961 |
| CardioMamba v2, 64 frames | 4.13 | 5.53 | 0.796 | 0.959 |
| Average of both 64-frame models* | **3.96** | **5.31** | **0.812** | **0.964** |

MAE (mean absolute error) and RMSE are in EF points, where lower is better. The app averages two clips per video, which gives an MAE of 4.12 for each 64-frame model and 3.95 for their average.

**Main findings**

- At the same clip length, CardioMamba v2 and R3D-18 were equally accurate (difference -0.004, 95% CI -0.15 to 0.15, p = 0.82).
- With one clip per video, longer clips reduced the error of R3D-18 from 4.36 to 4.14 (p = 0.002).
- In 160 patients with EF below 40%, CardioMamba v2 had a lower error than R3D-18 (6.06 vs 6.99, p = 0.004).*

\* Exploratory: examined after the test results were known, so it needs to be confirmed.

## Dataset

The models were trained on [EchoNet-Dynamic](https://echonet.github.io/dynamic/) from Stanford University, using its official split:

| Set | Videos |
|---|---|
| Training | 7,465 |
| Validation | 1,288 |
| Test | 1,277 |

**The dataset is not included in this repository.** Its Research Use Agreement does not allow the videos or labels to be redistributed. Request access through the official page.

## How it works

1. The video is read frame by frame and converted to greyscale.
2. Frames are cropped to a square and resized to 112 x 112 pixels if needed.
3. Every second frame is taken from the first 128 frames, giving a 64-frame clip.
4. Pixel values are normalised with the training set's mean and standard deviation.
5. Each model predicts EF for two clips and averages them.
6. The app averages the two models and shows the result.

## Project files

```
CardioAI-EF-Estimator/
├── app.py              Web interface
├── ef_pipeline.py      Video reading, preprocessing and prediction
├── networks.py         R3D-18 and CardioMamba v2 networks
├── requirements.txt    Libraries to install
├── models/             Put the two model files here
└── README.md
```

## Run it on your own computer

You need Python 3.10 or newer (64-bit), [Git](https://git-scm.com/downloads) and about 5 GB of free disk space.

### Windows

Open PowerShell or the VS Code terminal.

**1. Download the project**

```powershell
git clone https://github.com/Sonu-78/CardioAI-EF-Estimator.git
cd CardioAI-EF-Estimator
```

**2. Create a separate environment**

```powershell
python -m venv $HOME\ef_env
```

**3. Install all the libraries**

```powershell
& "$HOME\ef_env\Scripts\python.exe" -m pip install --upgrade pip
& "$HOME\ef_env\Scripts\python.exe" -m pip install -r requirements.txt
```

**4. Download the two models**

```powershell
curl.exe -L -o models/r3d18_T64_P2_best.pt https://github.com/Sonu-78/CardioAI-EF-Estimator/releases/download/v1.0/r3d18_T64_P2_best.pt
curl.exe -L -o models/cardiomamba_v2_T64_P2_best.pt https://github.com/Sonu-78/CardioAI-EF-Estimator/releases/download/v1.0/cardiomamba_v2_T64_P2_best.pt
```

You can also download them from the [Releases page](https://github.com/Sonu-78/CardioAI-EF-Estimator/releases) and move them into the `models` folder.

**5. Start the app**

```powershell
& "$HOME\ef_env\Scripts\python.exe" app.py
```

**6.** Open **http://127.0.0.1:7860** in your browser. Press **Ctrl+C** in the terminal to stop the app.

Next time, you only need steps 5 and 6.

### Mac or Linux

```bash
git clone https://github.com/Sonu-78/CardioAI-EF-Estimator.git
cd CardioAI-EF-Estimator

python3 -m venv ~/ef_env
source ~/ef_env/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

curl -L -o models/r3d18_T64_P2_best.pt https://github.com/Sonu-78/CardioAI-EF-Estimator/releases/download/v1.0/r3d18_T64_P2_best.pt
curl -L -o models/cardiomamba_v2_T64_P2_best.pt https://github.com/Sonu-78/CardioAI-EF-Estimator/releases/download/v1.0/cardiomamba_v2_T64_P2_best.pt

python app.py
```

Next time, run only:

```bash
source ~/ef_env/bin/activate
python app.py
```

### Install the libraries one by one

This is an alternative to `requirements.txt`. Run it with your environment's Python:

```bash
python -m pip install torch torchvision
python -m pip install gradio
python -m pip install opencv-python-headless
python -m pip install numpy pillow
```

### Options

| Command | What it does |
|---|---|
| `python app.py` | Runs the app on this computer only |
| `python app.py --port 7861` | Uses another port |
| `python app.py --share` | Also creates a temporary public link |

## Run it on GitHub (Codespaces)

Codespaces runs the app on a cloud computer, so nothing is installed on yours.

1. On the repository page, click **Code → Codespaces → Create codespace on main**.
2. Wait for the terminal. GitHub may install the libraries by itself. If it doesn't, run:

```bash
pip install -r requirements.txt
```

3. Download the models (first time only):

```bash
gh release download v1.0 --pattern "*_best.pt" --dir models
```

4. Start the app:

```bash
python app.py --share
```

5. Hold **Ctrl** and click the `gradio.live` link.

When you finish, press **Ctrl+C** and stop the codespace at [github.com/codespaces](https://github.com/codespaces). Anyone with the public link can use the app while it is running, so never upload real patient videos.

## Try it with a video

Request the dataset from the [official page](https://echonet.github.io/dynamic/), then try these test videos:

| Video | CardioMamba v2 | R3D-18 | Average |
|---|---|---|---|
| `0X490155F11EF9C102.avi` | 19.7% | 22.7% | 21.2% |
| `0X88E54370A17E06F.avi` | 47.8% | 48.1% | 48.0% |
| `0X238824F40F11736F.avi` | 64.6% | 64.4% | 64.5% |

1. Drag the video onto the **Echocardiogram video** box.
2. Choose a model, or leave it on **Average of all models**.
3. Click **Estimate EF**. The result usually appears within about 15 seconds.

## Troubleshooting

| Problem | Solution |
|---|---|
| `No module named 'gradio'` | Install the libraries again, using the same Python that starts the app |
| "No trained model found" | Put both `_best.pt` files directly inside the `models` folder |
| The model file is very small or won't load | The download failed. Get it from the Releases page instead |
| `python` is not recognized | Use `py` instead, or reinstall Python with **Add Python to PATH** ticked |
| Port 7860 is in use | Run `python app.py --port 7861` |
| The video can't be read | Use an AVI, MP4, MOV or MKV file that isn't damaged |

## Limitations

- The average error is about 4 EF points, and individual errors can exceed 10 points.
- Low EF tends to be overestimated.
- Only the first 128 frames of a video are used.
- The models expect a greyscale apical four-chamber view, cropped to the ultrasound image.
- They were trained and tested on data from one hospital and have not been checked on other machines or hospitals.
- Results are based on one training run per model.

**Future work:** repeat training with more random seeds, separate the effect of the Mamba layers from that of the volume task, and test on data from other hospitals.

## References

1. Ouyang D, He B, Ghorbani A, et al. [Video-based AI for beat-to-beat assessment of cardiac function](https://doi.org/10.1038/s41586-020-2145-8). *Nature*. 2020;580:252-256.
2. [EchoNet-Dynamic dataset](https://doi.org/10.71718/yqp5-y078). Stanford AIMI Center.
3. Gu A, Dao T. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752). arXiv:2312.00752. 2023.
4. Tran D, Wang H, Torresani L, et al. [A Closer Look at Spatiotemporal Convolutions for Action Recognition](https://openaccess.thecvf.com/content_cvpr_2018/html/Tran_A_Closer_Look_CVPR_2018_paper.html). CVPR. 2018.

## Author

**Your Name** ([Sonu-78](https://github.com/Sonu-78))
Your college and department
Supervisor: Supervisor's name
