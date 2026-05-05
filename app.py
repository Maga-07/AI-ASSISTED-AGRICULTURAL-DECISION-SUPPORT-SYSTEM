import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from gtts import gTTS
import io
import tempfile
import numpy as np

from models.caps_gnn_ssl import CapsGNNSLL
from disease_info import DISEASE_INFO

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

# LIME
from lime import lime_image
from skimage.segmentation import mark_boundaries

# ===============================
# PAGE CONFIG
# ===============================

st.set_page_config(
    page_title="AI Agriculture System",
    layout="wide"
)

# ===============================
# BACKGROUND STYLE + FONT SIZE
# ===============================

def set_background():

    st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            rgba(0,0,0,0.65),
            rgba(0,0,0,0.65)
        ),
        url("leaf_bg.jpg");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }

    h1 {
        font-size:60px !important;
        color:white !important;
        text-align:center;
        font-weight:bold;
    }

    h2 {
        font-size:38px !important;
        color:#2e7d32 !important;
    }

    h3 {
        font-size:30px !important;
    }

    p, div, span, label {
        font-size:24px !important;
    }

    .card {
        background-color: rgba(255,255,255,0.95);
        padding:35px;
        border-radius:15px;
        box-shadow:0px 6px 30px rgba(0,0,0,0.4);
        margin-top:20px;
    }

    .stButton>button {
        font-size:22px;
        background-color:#2e7d32;
        color:white;
        padding:12px 30px;
        border-radius:10px;
    }

    </style>
    """,
    unsafe_allow_html=True
    )

set_background()

# ===============================
# TITLE
# ===============================

st.markdown(
"<h1>AI-ASSISTED AGRICULTURAL DECISION SUPPORT SYSTEM</h1>",
unsafe_allow_html=True
)

# ===============================
# LANGUAGE SELECTOR
# ===============================

language = st.selectbox(
"🌍 Select Language",
["English","Tamil","Hindi"]
)

translations = {

"English":{
"prediction":"Prediction Result",
"cause":"Cause of Disease",
"treatment":"Treatment Advice",
"prevention":"Preventive Measures",
"pdf":"Generate PDF Report"
},

"Tamil":{
"prediction":"நோய் கண்டறிதல்",
"cause":"நோய் ஏற்படும் காரணம்",
"treatment":"சிகிச்சை ஆலோசனை",
"prevention":"தடுப்பு நடவடிக்கைகள்",
"pdf":"PDF அறிக்கை உருவாக்கு"
},

"Hindi":{
"prediction":"रोग पहचान",
"cause":"रोग का कारण",
"treatment":"उपचार सलाह",
"prevention":"रोकथाम उपाय",
"pdf":"PDF रिपोर्ट बनाएं"
}

}

T = translations[language]

# ===============================
# MODEL LOAD
# ===============================

CLASS_NAMES = [
    "Potato bell_Bacterial_Spot",
    "Potato bell_Healthy",
    "Potato Early Blight",
    "Potato Late Blight",
    "Potato Healthy",
    "Tomato Bacterial_spot",
    "Tomato Early Blight",
    "Tomato Late Blight",
    "Tomato Leaf Mold",
    "Tomato Septoria",
    "Tomato Spider_mite_Two_Spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato Yellow Curl",
    "Tomato_mosaic_virus",
    "Tomato Healthy"
]

@st.cache_resource
def load_model():

    model = CapsGNNSLL(num_classes=15)

    model.load_state_dict(
        torch.load("saved_model.pth", map_location="cpu")
    )

    model.eval()

    return model

model = load_model()

# ===============================
# IMAGE TRANSFORM
# ===============================

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ===============================
# IMAGE UPLOAD
# ===============================

uploaded_file = st.file_uploader(
"📤 Upload Leaf Image",
type=["jpg","jpeg","png"]
)

# ===============================
# PREDICTION FUNCTION
# ===============================

def predict(image):

    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img)

    probs = torch.nn.functional.softmax(output, dim=1)

    pred = torch.argmax(probs)

    confidence = probs[0][pred].item()

    return CLASS_NAMES[pred], confidence

# ===============================
# VOICE FUNCTION
# ===============================

def voice_output(text):

    tts = gTTS(text)

    audio_bytes = io.BytesIO()

    tts.write_to_fp(audio_bytes)

    audio_bytes.seek(0)

    st.audio(audio_bytes)

# ===============================
# SALIENCY MAP
# ===============================

def generate_saliency(image):

    img = transform(image).unsqueeze(0)
    img.requires_grad_()

    output = model(img)
    pred = output.argmax()

    score = output[0,pred]

    score.backward()

    saliency = img.grad.data.abs()

    saliency,_ = torch.max(saliency,dim=1)

    saliency = saliency.squeeze().numpy()

    saliency = (saliency - saliency.min())/(saliency.max()-saliency.min())

    return saliency

# ===============================
# LIME
# ===============================

def batch_predict(images):

    batch = torch.stack([
        transform(Image.fromarray(img))
        for img in images
    ])

    with torch.no_grad():
        outputs = model(batch)

    probs = torch.nn.functional.softmax(outputs, dim=1)

    return probs.numpy()

def lime_explain(image):

    explainer = lime_image.LimeImageExplainer()

    img = np.array(image)

    explanation = explainer.explain_instance(
        img,
        batch_predict,
        top_labels=1,
        hide_color=0,
        num_samples=1000
    )

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        num_features=5,
        hide_rest=False
    )

    return mark_boundaries(temp/255.0, mask)

# ===============================
# PDF GENERATOR
# ===============================

def generate_pdf(image,disease,confidence,info):

    pdf_file = tempfile.NamedTemporaryFile(delete=False,suffix=".pdf")

    styles = getSampleStyleSheet()

    elements=[]

    elements.append(
        Paragraph("AI Assisted Agricultural Decision Support Report",styles["Title"])
    )

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(f"<b>Predicted Disease:</b> {disease}",styles["Normal"])
    )

    elements.append(
        Paragraph(f"<b>Confidence Score:</b> {round(confidence*100,2)}%",styles["Normal"])
    )

    elements.append(Spacer(1,10))

    elements.append(
        Paragraph(f"<b>Cause:</b> {info['cause']}",styles["Normal"])
    )

    elements.append(
        Paragraph(f"<b>Treatment:</b> {info['treatment']}",styles["Normal"])
    )

    elements.append(
        Paragraph(f"<b>Prevention:</b> {info['prevention']}",styles["Normal"])
    )

    img_path=tempfile.NamedTemporaryFile(delete=False,suffix=".png").name
    image.save(img_path)

    elements.append(Spacer(1,20))
    elements.append(RLImage(img_path,width=300,height=300))

    doc=SimpleDocTemplate(pdf_file.name,pagesize=A4)
    doc.build(elements)

    return pdf_file.name

# ===============================
# MAIN APP
# ===============================

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image,width=400,caption="Uploaded Leaf Image")

    disease,confidence = predict(image)

    info = DISEASE_INFO.get(disease)

    st.markdown('<div class="card">',unsafe_allow_html=True)

    st.subheader(T["prediction"])

    st.write("**Detected Disease:**", disease)
    st.write("**Confidence:**", round(confidence*100,2),"%")

    if info:

        st.subheader(T["cause"])
        st.write(info["cause"])

        st.subheader(T["treatment"])
        st.write(info["treatment"])

        st.subheader(T["prevention"])
        st.write(info["prevention"])

        voice_text=f"The detected disease is {disease}. Treatment advice is {info['treatment']}."

    st.markdown('</div>',unsafe_allow_html=True)

    if st.button("🔊 Voice Explanation"):
        voice_output(voice_text)

    if st.button(T["pdf"]):

        pdf=generate_pdf(image,disease,confidence,info)

        with open(pdf,"rb") as f:

            st.download_button(
                "⬇ Download PDF Report",
                f,
                file_name="plant_disease_report.pdf",
                mime="application/pdf"
            )

    # ===============================
    # LIME EXPLANATION
    # ===============================

    st.subheader("🧠 AI LIME Explanation")

    if st.button("Show LIME Disease Region"):

        lime_img=lime_explain(image)

        st.image(
            lime_img,
            caption="LIME Highlighted Disease Region",
            use_column_width=True
        )

    # ===============================
    # SALIENCY MAP
    # ===============================

    st.subheader("🔥 Saliency Map Visualization")

    if st.button("Show Saliency Map"):

        saliency=generate_saliency(image)

        st.image(
            saliency,
            caption="Model Attention Saliency Map",
            use_column_width=True
        )

else:

    st.info("📷 Upload a leaf image to detect plant disease")