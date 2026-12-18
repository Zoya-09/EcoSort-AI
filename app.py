import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import pandas as pd
import json

# Page configuration

st.set_page_config(
    page_title="EcoSort AI",
    page_icon="♻️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# Load configuration and performance metrics

with open(BASE_DIR / "model_config.json") as file:
    config = json.load(file)

with open(BASE_DIR / "final_metrics.json") as file:
    metrics = json.load(file)


@st.cache_resource
def load_model():

    torch.set_num_threads(2)

    model = models.mobilenet_v3_small(
        weights=None
    )

    in_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        in_features,
        config["num_classes"]
    )

    model.load_state_dict(
        torch.load(
            BASE_DIR / "model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    transform = transforms.Compose([
        transforms.Resize((
            config["image_size"],
            config["image_size"]
        )),
        transforms.ToTensor(),
        transforms.Normalize(
            config["mean"],
            config["std"]
        )
    ])

    return model, transform


def predict(image):

    model, transform = load_model()

    tensor = transform(
        image.convert("RGB")
    ).unsqueeze(0)

    with torch.inference_mode():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )[0]

    confidence, idx = probabilities.max(dim=0)

    category = config["class_names"][idx.item()]

    return {
        "category": category,
        "confidence": confidence.item(),
        "probabilities": probabilities.tolist()
    }


# Sidebar navigation

st.sidebar.title("♻️ EcoSort AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Waste Classifier",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by fine-tuned MobileNetV3-Small"
)

# CLASSIFICATION PAGE

if page == "Waste Classifier":

    st.title("Intelligent Waste Classification")

    st.caption(
        "Upload an image to identify its waste material category."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Test Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    col2.metric(
        "Macro F1-Score",
        f"{metrics['macro_f1']:.2%}"
    )

    col3.metric(
        "Supported Categories",
        config["num_classes"]
    )

    st.divider()

    uploaded_files = st.file_uploader(
        "Upload waste images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True
    )

    prediction_records = []

    if uploaded_files:

        if len(uploaded_files) > 10:
            st.warning(
                "Processing the first 10 uploaded images."
            )

        for uploaded_file in uploaded_files[:10]:

            try:

                image = Image.open(
                    uploaded_file
                ).convert("RGB")

                result = predict(image)

                category = result["category"]

                confidence = result["confidence"]

                requires_review = (
                    confidence <
                    config["confidence_threshold"]
                )

                with st.container(border=True):

                    left, right = st.columns([1, 2])

                    with left:

                        st.image(
                            image,
                            caption=uploaded_file.name,
                            use_container_width=True
                        )

                    with right:

                        st.subheader(
                            category.capitalize()
                        )

                        st.metric(
                            "Model Confidence",
                            f"{confidence:.2%}"
                        )

                        st.progress(float(confidence))

                        if requires_review:

                            decision = "Manual Review"

                            st.warning(
                                "Low confidence. Manual inspection required."
                            )

                        else:

                            decision = (
                                f"{category.capitalize()} Bin"
                            )

                            st.success(
                                f"Simulated sorting: {decision}"
                            )

                        probability_df = pd.DataFrame({
                            "Category": config["class_names"],
                            "Probability": result["probabilities"]
                        })

                        st.bar_chart(
                            probability_df,
                            x="Category",
                            y="Probability"
                        )

                prediction_records.append({
                    "Filename": uploaded_file.name,
                    "Predicted Category": category,
                    "Confidence": round(confidence, 4),
                    "Sorting Decision": decision
                })

            except Exception as error:

                st.error(
                    f"Unable to process {uploaded_file.name}"
                )

        if prediction_records:

            st.subheader("Prediction Summary")

            results_df = pd.DataFrame(
                prediction_records
            )

            st.dataframe(
                results_df,
                use_container_width=True
            )

            st.download_button(
                "Download Prediction Report",
                data=results_df.to_csv(index=False),
                file_name="ecosort_predictions.csv",
                mime="text/csv"
            )

    else:

        st.info(
            "Upload a clear image containing one dominant waste item."
        )

    st.caption(
        "Research prototype. Confidence scores do not guarantee "
        "correctness, and sorting recommendations are simulated."
    )


# MODEL PERFORMANCE PAGE

elif page == "Model Performance":

    st.title("Model Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{metrics['macro_precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{metrics['macro_recall']:.2%}"
    )

    c4.metric(
        "Macro F1",
        f"{metrics['macro_f1']:.2%}"
    )

    st.subheader("Model Comparison")

    comparison_path = (
        BASE_DIR / "model_comparison.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(
            comparison_path
        )

        for column in [
            "Validation Accuracy",
            "Validation Macro F1"
        ]:

            comparison[column] = (
                comparison[column] * 100
            ).round(2)

        st.dataframe(
            comparison,
            use_container_width=True
        )

    st.subheader("Confidence-Based Sorting")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Automatic Sorting Coverage",
        f"{metrics['automatic_sorting_coverage']:.2%}"
    )

    c2.metric(
        "Accepted Prediction Accuracy",
        f"{metrics['accepted_prediction_accuracy']:.2%}"
    )

    c3.metric(
        "Manual Review Rate",
        f"{metrics['manual_review_rate']:.2%}"
    )

    st.subheader("Confusion Matrix")

    matrix_path = (
        BASE_DIR / "final_confusion_matrix.png"
    )

    if matrix_path.exists():

        st.image(
            str(matrix_path),
            use_container_width=True
        )

    st.subheader("Class-wise Performance")

    report_path = (
        BASE_DIR / "classification_report.csv"
    )

    if report_path.exists():

        report = pd.read_csv(
            report_path,
            index_col=0
        )

        st.dataframe(
            report.round(4),
            use_container_width=True
        )


# ABOUT PAGE

else:

    st.title("About EcoSort AI")

    st.write(
        """
        EcoSort AI is an applied machine learning
        project for intelligent waste material
        classification and simulated automated sorting.
        """
    )

    st.subheader("Dataset")

    st.write(
        """
        Merged Waste Classification Dataset (MWCD), 2026.

        - Original images: 35,168
        - Cleaned images: 32,673
        - Excluded records: 2,495
        - Training images: 22,871
        - Validation images: 4,901
        - Testing images: 4,901
        - Waste categories: 9
        """
    )

    st.subheader("Methodology")

    st.markdown(
        """
        - Exploratory data analysis
        - Data quality assessment and duplicate removal
        - Stratified dataset splitting
        - Image augmentation
        - Weighted cross-entropy loss
        - ResNet18 and MobileNetV3 comparison
        - Partial fine-tuning
        - Confidence-based inference
        """
    )

    st.subheader("Dataset Source")

    st.markdown(
        "[Merged Waste Classification Dataset (MWCD)]"
        "(https://doi.org/10.17632/x863v66fv3.1)"
    )

    st.subheader("Limitations")

    st.write(
        """
        The model has been evaluated on a held-out
        portion of the merged dataset. Near-duplicate
        leakage, unseen waste categories, mixed-material
        objects and industrial deployment performance
        require further investigation.
        """
    )
