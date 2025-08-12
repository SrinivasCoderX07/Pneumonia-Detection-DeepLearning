# 🩺 Pneumonia Detection using Deep Learning

This is a Streamlit web application that detects **Pneumonia** in chest X-ray images using a trained Convolutional Neural Network (CNN) model with TensorFlow & Keras.
It includes a Streamlit web app for deployment and voice feedback for predictions.


## 💻 How to Run the Project

### 1. Clone or Download the Project Folder

Make sure the following files are inside one folder:
- `app.py`
- `pneumonia_model.h5`
- `requirements.txt`
- `README.md`
- `train_model.py`

### 2. Install Dependencies

Use the following command to install all required libraries:

pip install -r requirements.txt

### 3. 📊 Dataset
We use the Chest X-Ray Images (Pneumonia) dataset from Kaggle:
🔗 Dataset Link:
   https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Folder structure for dataset:
dataset/
│── train/
│   ├── NORMAL/
│   ├── PNEUMONIA/
│── val/
│   ├── NORMAL/
│   ├── PNEUMONIA/
│── test/
    ├── NORMAL/
    ├── PNEUMONIA/

### 4. 🏋️‍♂️ Model Training
Run the training script:

python train_model.py

### 3. 💻 Running the Web App
To start the Streamlit app:
In the terminal, navigate to the project folder and run:

streamlit run app.py

This will start the Streamlit app in your default web browser.

## 🧪 Model Information

- Model Type: CNN (Convolutional Neural Network)
- Input Size: 224x224 pixels
- Output: Binary classification – Pneumonia or Normal

## 📂 Folder Structure

Pneumonia_Detection_Project/
├── app.py
├── pneumonia_model.h5
├── README.md
└── requirements.txt
└── train_model.py


## 📦 Requirements

This app requires the following Python packages:

- `tensorflow==2.15.0`
- `scikit-learn`
- `streamlit`
- `matplotlib`
- `pillow`
- `gTTS`
- `numpy`


You can install them using the `requirements.txt` file.

## 🛡️ Disclaimer

This tool is for **educational and research purposes only**. It is not intended for medical diagnosis or treatment.

## 🙌 Credits

Developed by Sai Srinivas  
Project: **Pneumonia Detection from Chest X-rays using Deep Learning**





