# ==========================================
# DEEPFAKE DETECTION USING RESNET18
# STREAMLIT APP - PART 1
# ==========================================

import streamlit as st

import torch
import torch.nn as nn

from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from PIL import Image

# ------------------------------------------
# PAGE CONFIG
# ------------------------------------------

st.set_page_config(
    page_title="Deepfake Detection",
    page_icon="🧠",
    layout="centered"
)

# ------------------------------------------
# DEVICE
# ------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------
# LOAD RESNET18 MODEL
# ------------------------------------------

weights = ResNet18_Weights.DEFAULT

model = models.resnet18(weights=weights)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace final layer
model.fc = nn.Sequential(

    nn.Linear(model.fc.in_features, 256),

    nn.ReLU(),

    nn.Dropout(0.5),

    nn.Linear(256, 1)

)

# ------------------------------------------
# LOAD TRAINED MODEL
# ------------------------------------------

MODEL_PATH = r"D:\Deepfake_Detection_project\models\best_model.pth"

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)

model.eval()

print("✅ Best Model Loaded Successfully")
# ==========================================
# STREAMLIT APP - PART 2
# IMAGE TRANSFORM + UI
# ==========================================

# ------------------------------------------
# IMAGE TRANSFORM
# ------------------------------------------

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

# ------------------------------------------
# TITLE
# ------------------------------------------

st.title("🧠 Deepfake Detection using ResNet18")

st.write(
    "Upload a face image and the model will predict whether it is **REAL** or **FAKE**."
)

st.markdown("---")

# ------------------------------------------
# FILE UPLOADER
# ------------------------------------------

uploaded_file = st.file_uploader(

    "Choose a Face Image",

    type=["jpg", "jpeg", "png"]

)

# ------------------------------------------
# DISPLAY IMAGE
# ------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # --------------------------------------
    # PREPROCESS IMAGE
    # --------------------------------------

    input_tensor = transform(image)

    input_tensor = input_tensor.unsqueeze(0)

    input_tensor = input_tensor.to(device)

    st.success("✅ Image Loaded Successfully")

# ==========================================
# STREAMLIT APP - PART 3
# PREDICTION
# ==========================================

    # --------------------------------------
    # PREDICTION
    # --------------------------------------

    with torch.no_grad():

        output = model(input_tensor)

        probability = torch.sigmoid(output).item()

    # --------------------------------------
    # DISPLAY RAW OUTPUT
    # --------------------------------------

    st.write("Raw Output :", round(output.item(), 4))

    st.write("Probability :", round(probability, 4))

    # --------------------------------------
    # FINAL PREDICTION
    # --------------------------------------

    if probability >= 0.5:

        prediction = "FAKE"

        confidence = probability * 100

        st.error("🚨 Prediction : FAKE")

    else:

        prediction = "REAL"

        confidence = (1 - probability) * 100

        st.success("✅ Prediction : REAL")

    # --------------------------------------
    # CONFIDENCE SCORE
    # --------------------------------------

    st.write(f"### Confidence : {confidence:.2f}%")

    st.progress(float(confidence / 100))
    # ==========================================
# STREAMLIT APP - PART 4
# PROFESSIONAL UI
# ==========================================

    st.markdown("---")

    st.subheader("Prediction Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Prediction",
            value=prediction
        )

    with col2:
        st.metric(
            label="Confidence",
            value=f"{confidence:.2f}%"
        )

    st.markdown("---")

    if prediction == "REAL":

        st.info(
            """
            ✅ The uploaded image appears to be a **REAL** face.

            This prediction is generated using a **ResNet18 Transfer Learning Model**.
            """
        )

    else:

        st.warning(
            """
            🚨 The uploaded image appears to be a **FAKE / Deepfake**.

            Please verify the image before making any decisions.
            """
        )

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Deepfake Detection")

st.sidebar.markdown("---")

st.sidebar.write("### Model")

st.sidebar.success("ResNet18 (Transfer Learning)")

st.sidebar.write("### Image Size")

st.sidebar.info("224 × 224")

st.sidebar.write("### Classes")

st.sidebar.write("• REAL")
st.sidebar.write("• FAKE")

st.sidebar.markdown("---")

st.sidebar.write("### Test Accuracy")

st.sidebar.success("98.74%")

st.sidebar.markdown("---")

st.sidebar.caption("Developed using PyTorch + Streamlit")