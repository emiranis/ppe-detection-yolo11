# Construction PPE Detection with YOLO11n

Deep Learning - Lab Assignment 2 (Vizja University) - Emir Anış

**Live app:** https://ppe-detection-emir.streamlit.app

## Problem
On construction sites workers must wear personal protective equipment (PPE) such as helmets and safety vests. The goal of this project is a web application that finds workers, their PPE and missing PPE in an uploaded photo. It shows bounding boxes, class labels, confidence scores, the number of objects per class and the inference time.

## Dataset
- **Construction-PPE dataset** by Ultralytics: https://docs.ultralytics.com/datasets/detect/construction-ppe/
- Licence: **CC BY 4.0** (Creative Commons Attribution 4.0). The sample images in `samples/` come from this dataset.
- 1000 images (800 train, 200 val in the downloaded version), 14,863 boxes, 12 classes: helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest.
- The dataset has no test split, so I moved 100 random training images (seed 42) into a held-out test set. Final split: 700 train / 200 val / 100 test.

## Model
- Pretrained model: **YOLO11n** (`yolo11n.pt`, trained on COCO) from Ultralytics: https://docs.ultralytics.com/models/yolo11/ , https://github.com/ultralytics/ultralytics
- The model was fine-tuned on the Construction-PPE dataset. The app uses the fine-tuned weights `best.pt` (5.5 MB), not the original `yolo11n.pt`.

## Training setup
| Parameter | Value |
|---|---|
| Model | YOLO11n (pretrained on COCO) |
| Epochs | 30 |
| Image size | 640 x 640 |
| Batch size | 16 |
| Optimizer | AdamW (chosen automatically by Ultralytics, lr = 0.000625) |
| Seed | 42 |
| Hardware | Google Colab, Tesla T4 GPU (about 12 minutes) |

The full training and evaluation is in the Colab notebook `DL_Lab2_Emir_Anis.ipynb`.

## Results on the held-out test set (100 images)
| Metric | Value |
|---|---|
| Precision | 0.840 |
| Recall | 0.674 |
| F1-score | 0.748 |
| mAP@0.5 | 0.731 |
| mAP@0.5:0.95 | 0.522 |
| Inference time (T4 GPU, model only) | about 6.5 ms / image |

Per class (test set):

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| helmet | 0.916 | 0.816 | 0.870 | 0.682 |
| gloves | 0.875 | 0.706 | 0.786 | 0.610 |
| vest | 0.942 | 0.869 | 0.910 | 0.707 |
| boots | 0.802 | 0.679 | 0.734 | 0.533 |
| goggles | 0.865 | 0.924 | 0.924 | 0.577 |
| Person | 0.907 | 0.869 | 0.920 | 0.752 |
| no_helmet | 0.840 | 0.427 | 0.465 | 0.287 |
| no_goggle | 0.633 | 0.288 | 0.427 | 0.123 |
| no_gloves | 0.871 | 0.521 | 0.603 | 0.372 |
| no_boots | 0.827 | 0.769 | 0.819 | 0.667 |
| forklift | 0.736 | 0.768 | 0.814 | 0.589 |
| no_vest | 0.869 | 0.454 | 0.501 | 0.363 |

Before fine-tuning, the COCO model could only find `person` and could not detect any PPE class.

## How the app handles invalid input
1. A file that is not an image (for example a text file renamed to `.jpg`) is rejected.
2. Very small images and empty (one colour) images are rejected before the model runs.
3. After detection, a photo is accepted only if the model finds a worker (`Person`, confidence >= 0.50) **and** a helmet or a safety vest (confidence >= 0.50). Otherwise the app says that the image does not look like a construction-site photo with workers and shows no prediction.

Tests in the notebook: a street photo with a bus, a photo of two men in suits, an empty grey image and a text file were all rejected; 85 of the 100 construction test images were accepted.

## Repository structure
```
app.py            Streamlit page
detector.py       helper functions and the rule that rejects unrelated images
model/            fine-tuned YOLO11n weights (best.pt split in two parts because of the GitHub web upload limit; app.py joins them at start)
requirements.txt  Python libraries (CPU version of PyTorch)
packages.txt      system libraries needed by OpenCV on Streamlit Community Cloud
samples/          three test images for the sample buttons
images/           screenshots of the app
```

## How to run locally
```bash
git clone https://github.com/emiranis/ppe-detection-yolo11.git
cd ppe-detection-yolo11
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501 in the browser.

## How to test
1. Click "Use sample 1", "Use sample 2" or "Use sample 3" - the app shows the boxes, the table of detections, the number of objects per class, the total and the inference time. The result image can be downloaded.
2. Upload your own construction-site photo (JPG or PNG).
3. Upload an unrelated photo (for example a street, an animal or a landscape) - the app should reject it with a message.

## Deployment
The app is deployed on Streamlit Community Cloud from this repository (branch `main`, file `app.py`). No API keys or secrets are needed.

## Screenshots
Detection on a sample construction photo:

![Detection](images/app_detection.jpg)

An unrelated image (a screenshot of a web page) is rejected and no prediction is shown:

![Rejection](images/app_rejection.jpg)

## Acknowledgements
- Construction-PPE dataset by Ultralytics (CC BY 4.0)
- YOLO11 and the Ultralytics library (AGPL-3.0 licence, see https://www.ultralytics.com/license)
- PyTorch, Streamlit, OpenCV, pandas, NumPy, Pillow

## Licence
The code in this repository is released under the GNU AGPL-3.0 licence (see `LICENSE`), the same licence as the Ultralytics library it uses. The dataset images and the Ultralytics library keep their own licences listed above.
