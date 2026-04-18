import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
import os
from streamlit_cropper import st_cropper

from src.config import *
from src.model import CRNN

st.set_page_config(page_title="Handwritten Text Recognition", layout="centered")

@st.cache_resource
def load_model():
    model = CRNN(num_classes=NUM_CLASSES)
    if os.path.exists(MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=torch.device('cpu')))
        model.eval()
        return model
    else:
        return None

def process_image(img, width=IMAGE_WIDTH, height=IMAGE_HEIGHT):
    # Convert PIL directly to np grayscale array
    img = np.array(img.convert('L'))
    
    # Calculate aspect ratio of the cropped image
    h, w = img.shape
    ratio = w / h
    new_w = int(height * ratio)
    if new_w > width:
        new_w = width
        
    img = cv2.resize(img, (new_w, height))
    
    # Pad width with white background (255) if necessary
    padded_img = np.full((height, width), 255, dtype=np.uint8)
    # Center the word horizontally or left-align? Left-align is standard for CTC
    padded_img[:, :new_w] = img
    
    # Normalize to [0, 1]
    padded_img = padded_img.astype(np.float32) / 255.0
    
    # Add batch and channel dimension (1, 1, H, W)
    tensor_img = torch.from_numpy(padded_img).unsqueeze(0).unsqueeze(0)
    return tensor_img, padded_img

def decode_prediction(pred_tensor):
    # greedy decode
    pred_indices = pred_tensor.argmax(dim=2)  # (T, 1) -> (T,)
    pred_indices = pred_indices.squeeze(1).numpy()
    
    decoded = []
    prev_idx = -1
    for idx in pred_indices:
        if idx != BLANK_INDEX and idx != prev_idx:
            # Shift by 1 because 0 is blank
            if idx - 1 < len(ALPHABET):
                decoded.append(ALPHABET[idx - 1])
        prev_idx = idx
        
    return "".join(decoded)

st.title("✍️ Handwritten Text Recognition")
st.markdown("This application uses a Convolutional Recurrent Neural Network (CRNN) to read handwritten words.")

model = load_model()

if model is None:
    st.warning("⚠️ Model not found! Please train the model first by running `python src/train.py`")
else:
    uploaded_file = st.file_uploader("Upload an image of a handwritten word...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.markdown("### Step 1: Draw a box around the word")
        # Interactive Cropper
        cropped_image = st_cropper(image, realtime_update=True, box_color='#0000FF', aspect_ratio=None)
        
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(cropped_image, caption='Cropped Input', use_container_width=True)
            
        with st.spinner("Recognizing text..."):
            # Preprocess the cropped image
            input_tensor, debug_img = process_image(cropped_image)
            st.image(debug_img, caption="What the AI sees (Preprocessed)", width=300)
            
            # Predict
            with torch.no_grad():
                # output shape: (T, 1, C)
                output = model(input_tensor)
                prediction = decode_prediction(output)
        
        with col2:
            st.success("Recognition Result:")
            st.markdown(f"<h3 style='text-align: center; color: blue;'>{prediction}</h3>", unsafe_allow_html=True)

st.markdown("---")
st.markdown("### How it works")
st.markdown("1. **Upload** an image containing a single word.")
st.markdown("2. The **CNN** extracts image features.")
st.markdown("3. The **Bidirectional LSTM** interprets the sequence of features.")
st.markdown("4. The **CTC (Connectionist Temporal Classification)** decoder outputs the text.")
