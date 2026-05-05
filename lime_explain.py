import numpy as np
import torch
import cv2
from lime import lime_image
from skimage.segmentation import slic
from torchvision import transforms
from PIL import Image


def lime_explain(model, image, transform, class_names):
    """
    image: numpy array (H, W, 3)
    """

    device = next(model.parameters()).device

    # ===============================
    # 1️⃣ REMOVE BACKGROUND (VERY IMPORTANT)
    # ===============================
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    image = cv2.bitwise_and(image, image, mask=mask)

    # ===============================
    # 2️⃣ LIME PREDICTION FUNCTION
    # ===============================
    def predict_fn(images):
        model.eval()
        batch = []

        for img in images:
            img = Image.fromarray(img.astype("uint8"))
            img = transform(img)
            batch.append(img)

        batch = torch.stack(batch).to(device)

        with torch.no_grad():
            outputs = model(batch)
            probs = torch.softmax(outputs, dim=1)

        return probs.cpu().numpy()

    # ===============================
    # 3️⃣ CREATE LIME EXPLAINER
    # ===============================
    explainer = lime_image.LimeImageExplainer()

    # 🔥 BETTER SUPERPIXELS
    segments = slic(
        image,
        n_segments=200,      # 🔥 more segments = finer regions
        compactness=10,
        sigma=1
    )

    explanation = explainer.explain_instance(
        image=image,
        classifier_fn=predict_fn,
        labels=[0],
        top_labels=1,
        hide_color=0,
        num_samples=2000,    # 🔥 higher = better explanation
        segmentation_fn=lambda x: segments
    )

    # ===============================
    # 4️⃣ GET HIGHLIGHTED IMAGE
    # ===============================
    temp, mask = explanation.get_image_and_mask(
        label=explanation.top_labels[0],
        positive_only=True,      # 🔥 only disease-supporting regions
        num_features=10,         # 🔥 fewer but stronger regions
        hide_rest=False
    )

    # ===============================
    # 5️⃣ DRAW CLEAR BOUNDARIES
    # ===============================
    highlighted = image.copy()
    highlighted[mask == 1] = [255, 0, 0]  # 🔴 disease regions

    overlay = cv2.addWeighted(image, 0.6, highlighted, 0.4, 0)

    return overlay

