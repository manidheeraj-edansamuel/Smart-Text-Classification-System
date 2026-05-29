import streamlit as st
from transformers import pipeline

# Page Config
st.title("📚 Smart Text Classification System")

st.write("Enter any text and classify it into multiple categories.")

# Load Model
@st.cache_resource
def load_model():
    return pipeline("zero-shot-classification")

classifier = load_model()

# User Text Input
text = st.text_area(
    "Enter your text:",
    placeholder="Type your sentence or paragraph here..."
)

# Labels
default_labels = """
technology,
politics,
sports,
entertainment,
finance,
education,
health,
business,
science,
travel,
food,
fashion,
music,
movies,
gaming,
art,
history,
nature,
social media,
environment,
space,
automobile,
crime,
law,
marketing,
startup,
artificial intelligence,
machine learning,
deep learning,
coding
"""

labels_input = st.text_area(
    "Enter labels separated by commas:",
    value=default_labels,
    height=200
)

# Button
if st.button("Classify Text"):

    if text.strip() == "":
        st.warning("Please enter some text.")
    else:

        candidate_labels = [
            label.strip()
            for label in labels_input.split(",")
            if label.strip() != ""
        ]

        # Prediction
        result = classifier(text, candidate_labels)

        st.subheader("📊 Classification Results")

        # Scores
        for label, score in zip(result["labels"], result["scores"]):
            st.write(f"✅ {label} → {score:.4f}")

        # Top Result
        st.success(f"🏆 Top Prediction: {result['labels'][0]}")

        # Progress Bars
        st.subheader("📈 Confidence Scores")

        for label, score in zip(result["labels"], result["scores"]):
            st.write(label)
            st.progress(float(score))