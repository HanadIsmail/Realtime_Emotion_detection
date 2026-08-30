# Realtime Emotion Detection

A real-time facial emotion detection system built with OpenCV and a custom CNN model trained in Keras/TensorFlow. It detects faces via webcam and classifies each face into one of 5 emotions.

## Emotions Detected
- Angry
- Happy
- Neutral
- Sad
- Surprised

## Project Structure
```
Realtime_Emotion_detection/
│
├── Emotion/                        # Raw dataset, organized in subfolders per emotion class
├── data/                           # Preprocessed data
│   ├── images.p                    # Pickled grayscale images (48x48)
│   └── labels.p                    # Pickled labels
│
├── Emotion Zip.ipynb                # Preprocessing: reads images, converts to grayscale, resizes, pickles
├── Model_Training(Emotion).ipynb    # Builds & trains the CNN, saves the model
├── Detection.ipynb                  # Real-time webcam emotion detection
│
├── Emotion_detection_model_new.h5   # Trained CNN model
└── haarcascade_frontalface_default.xml  # Haar Cascade face detector
```

## Pipeline

### 1. Data Preprocessing — `Emotion Zip.ipynb`
- Reads images from the `Emotion/` folder (one subfolder per emotion class)
- Converts each image to grayscale and resizes to 48x48
- Stores images and labels as NumPy arrays
- Pickles them to `data/images.p` and `data/labels.p`

### 2. Model Training — `Model_Training(Emotion).ipynb`
- Loads the pickled images/labels
- Label-encodes the emotion classes, then one-hot encodes them
- Normalizes pixel values (0–1) and reshapes to `(48, 48, 1)`
- Splits data into train/test sets (90/10)
- Trains a CNN:
  - 3 Conv2D + MaxPooling blocks (50 → 64 → 64 filters)
  - Flatten → Dense(256, ReLU) → Dense(5, Softmax)
  - Optimizer: Adam (lr=0.001), Loss: categorical crossentropy
  - Trained for 15 epochs
- Saves the trained model as `Emotion_detection_model_new.h5`

### 3. Real-Time Detection — `Detection.ipynb`
- Loads the trained `.h5` model and the Haar Cascade face detector
- Captures webcam feed with OpenCV
- Detects faces frame-by-frame, preprocesses each face (grayscale, resize to 48x48, normalize)
- Predicts the emotion and overlays a bounding box + label on the live video
- Press `q` to quit

## Requirements
```
opencv-python
numpy
tensorflow
keras
scikit-learn
matplotlib
```

## Usage
1. Run `Emotion Zip.ipynb` to preprocess your dataset into `data/images.p` and `data/labels.p`.
2. Run `Model_Training(Emotion).ipynb` to train the CNN and generate `Emotion_detection_model_new.h5`.
3. Run `Detection.ipynb` to launch real-time webcam emotion detection.

> Note: File paths in the notebooks are currently hardcoded to a local machine (`C:\Users\KIIT\...`). Update these paths before running on a different system.
