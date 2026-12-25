import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
from datetime import datetime
from pathlib import Path
import io

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
LOG_FILE = DATA_DIR / "waste_log.csv"
REQUEST_FILE = DATA_DIR / "collection_requests.csv"

st.set_page_config(page_title="SmartWaste AI", page_icon="♻️", layout="wide")

CATEGORIES = {
    "Plastic": {
        "bin": "Dry / recyclable waste bin",
        "instruction": "Empty and rinse the container. Keep it dry and send it for plastic recycling where accepted.",
        "examples": "Bottles, food containers, packaging",
        "color": "#2878B5"
    },
    "Paper & Cardboard": {
        "bin": "Dry / recyclable waste bin",
        "instruction": "Keep paper clean and dry. Flatten cardboard boxes before recycling.",
        "examples": "Newspapers, cartons, cardboard",
        "color": "#8C6D31"
    },
    "Metal": {
        "bin": "Dry / recyclable waste bin",
        "instruction": "Rinse food residue from cans and keep sharp edges safely covered.",
        "examples": "Aluminium cans, steel tins",
        "color": "#64748B"
    },
    "Glass": {
        "bin": "Glass collection / recyclable waste",
        "instruction": "Keep glass separate. Wrap broken glass securely and follow local collection rules.",
        "examples": "Glass bottles and jars",
        "color": "#0F766E"
    },
    "Organic / Wet": {
        "bin": "Wet / compostable waste bin",
        "instruction": "Place fruit and vegetable scraps in the wet-waste bin for composting where available.",
        "examples": "Fruit peels, vegetable scraps, food leftovers",
        "color": "#3F8F46"
    },
    "E-waste": {
        "bin": "Authorised e-waste collection",
        "instruction": "Do not put electronics in household bins. Use an authorised e-waste collection point.",
        "examples": "Cables, chargers, circuit boards, small electronics",
        "color": "#7C3AED"
    },
    "Textile": {
        "bin": "Reuse / textile collection",
        "instruction": "Donate wearable items or use a textile collection service. Keep them dry and clean.",
        "examples": "Clothes, fabric scraps, shoes",
        "color": "#C2417A"
    },
    "Other / Unclear": {
        "bin": "Check local waste rules",
        "instruction": "The image is not confidently matched to a supported category. Check local disposal guidance.",
        "examples": "Mixed or unidentified items",
        "color": "#64748B"
    }
}

PROMPTS = {
    "Plastic": "a photo of plastic waste such as a plastic bottle, plastic packaging or plastic container",
    "Paper & Cardboard": "a photo of waste paper, newspaper, cardboard or a cardboard box",
    "Metal": "a photo of metal waste such as an aluminium can or metal tin",
    "Glass": "a photo of glass waste such as a glass bottle or glass jar",
    "Organic / Wet": "a photo of organic wet waste such as fruit peels, vegetable scraps or leftover food",
    "E-waste": "a photo of electronic waste such as an old charger, cable, phone or circuit board",
    "Textile": "a photo of textile waste such as old clothes, fabric or shoes",
    "Other / Unclear": "a photo of a non-waste object or an item that does not fit the other waste categories"
}

def ensure_csv(path, columns):
    if not path.exists():
        pd.DataFrame(columns=columns).to_csv(path, index=False)

ensure_csv(LOG_FILE, ["timestamp", "category", "confidence", "filename"])
ensure_csv(REQUEST_FILE, ["timestamp", "name", "area", "waste_type", "quantity", "notes", "status"])

@st.cache_resource(show_spinner="Loading AI image model for the first time...")
def load_classifier():
    from transformers import pipeline
    return pipeline(
        task="zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=-1
    )

def classify_image(image):
    classifier = load_classifier()
    labels = list(PROMPTS.values())
    results = classifier(image, candidate_labels=labels)
    reverse = {v: k for k, v in PROMPTS.items()}
    cleaned = [{"category": reverse.get(x["label"], "Other / Unclear"),
                "score": float(x["score"])} for x in results]
    cleaned.sort(key=lambda x: x["score"], reverse=True)
    return cleaned

def load_data(path):
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()

def add_prediction(category, confidence, filename):
    df = load_data(LOG_FILE)
    new_row = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "category": category,
        "confidence": round(confidence, 4),
        "filename": filename
    }])
    pd.concat([df, new_row], ignore_index=True).to_csv(LOG_FILE, index=False)

def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)

# Sidebar
with st.sidebar:
    st.title("♻️ SmartWaste AI")
    st.caption("AI-powered waste segregation assistant")
    page = st.radio("Navigate", ["AI Waste Detection", "Dashboard", "Collection Request", "About Project"])
    st.divider()
    st.caption("Hackathon MVP • Python + Streamlit")

st.title("♻️ SmartWaste AI")
st.write("Identify common waste types, learn how to segregate them, and track waste activity.")

if page == "AI Waste Detection":
    st.subheader("AI Waste Detection")
    st.write("Upload a clear photo of one waste item. For best results, use a well-lit image with the item visible.")
    uploaded = st.file_uploader("Upload waste image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        try:
            image = Image.open(uploaded).convert("RGB")
            left, right = st.columns([1, 1])
            with left:
                st.image(image, caption="Uploaded image", use_container_width=True)
            with right:
                st.markdown("#### Image details")
                st.write(f"**File:** {uploaded.name}")
                st.write(f"**Size:** {image.width} × {image.height}")
                if st.button("🔍 Detect Waste", type="primary", use_container_width=True):
                    try:
                        with st.spinner("AI is analysing the image..."):
                            predictions = classify_image(image)
                        top = predictions[0]
                        category = top["category"]
                        confidence = top["score"]
                        # CLIP scores are similarity scores, not calibrated probabilities.
                        st.session_state["last_prediction"] = {
                            "category": category, "confidence": confidence,
                            "predictions": predictions, "filename": uploaded.name
                        }
                        add_prediction(category, confidence, uploaded.name)
                    except Exception as e:
                        st.error("The AI model could not be loaded. Check your internet connection and installed requirements, then try again.")
                        st.exception(e)
            result = st.session_state.get("last_prediction")
            if result and result.get("filename") == uploaded.name:
                st.divider()
                category = result["category"]
                confidence = result["confidence"]
                info = CATEGORIES[category]
                st.subheader("Detection result")
                c1, c2, c3 = st.columns(3)
                c1.metric("Predicted category", category)
                c2.metric("Model similarity score", f"{confidence*100:.1f}%")
                c3.metric("Suggested bin", info["bin"])
                if confidence < 0.25:
                    st.warning("Low match score: this prediction may be unreliable. Try a clearer photo with one item only.")
                elif confidence < 0.40:
                    st.info("Moderate match score: check the top alternatives before deciding.")
                else:
                    st.success("The model found a stronger match. Still check the item and local waste rules.")
                st.markdown("#### How to dispose of it")
                st.write(info["instruction"])
                st.caption(f"Examples in this category: {info['examples']}")
                st.markdown("#### Other possible matches")
                chart_df = pd.DataFrame(result["predictions"][:5])
                chart_df["Similarity score"] = chart_df["score"] * 100
                fig = px.bar(chart_df, x="Similarity score", y="category", orientation="h",
                             title="Top 5 model matches", text_auto=".1f")
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title="Similarity score (%)")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Important: CLIP similarity scores are not calibrated probabilities or proof that an item is recyclable. Mixed materials and local rules can change disposal instructions.")
        except Exception:
            st.error("This image could not be opened. Please upload a JPG, PNG, or WEBP image.")

elif page == "Dashboard":
    st.subheader("Waste Activity Dashboard")
    df = load_data(LOG_FILE)
    if df.empty:
        st.info("No detections recorded yet. Go to AI Waste Detection and analyse a sample image to populate the dashboard.")
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        total = len(df)
        unique = df["category"].nunique()
        avg = pd.to_numeric(df["confidence"], errors="coerce").mean() * 100
        a, b, c = st.columns(3)
        a.metric("Total detections", total)
        b.metric("Waste categories", unique)
        c.metric("Average similarity score", f"{avg:.1f}%")
        counts = df["category"].value_counts().rename_axis("Category").reset_index(name="Detections")
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(px.pie(counts, names="Category", values="Detections",
                                   title="Waste category distribution", hole=0.45),
                            use_container_width=True)
        with col2:
            st.plotly_chart(px.bar(counts, x="Category", y="Detections",
                                   title="Detections by category", text_auto=True),
                            use_container_width=True)
        st.markdown("#### Recent detections")
        st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True)
        st.download_button("⬇️ Download detection history (CSV)", df.to_csv(index=False).encode("utf-8"),
                           "smartwaste_detection_history.csv", "text/csv")

elif page == "Collection Request":
    st.subheader("Request a Waste Collection")
    st.write("This is a demo request register. It does not dispatch a real collection service.")
    with st.form("collection_form"):
        name = st.text_input("Your name")
        area = st.text_input("Area / locality")
        waste_type = st.selectbox("Waste type", list(CATEGORIES.keys())[:-1])
        quantity = st.selectbox("Approximate quantity", ["Small bag", "1–2 bags", "3–5 bags", "Large quantity"])
        notes = st.text_area("Additional notes (optional)")
        submitted = st.form_submit_button("Submit request", type="primary")
    if submitted:
        if not name.strip() or not area.strip():
            st.error("Please enter your name and area.")
        else:
            req = load_data(REQUEST_FILE)
            row = pd.DataFrame([{
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "name": name.strip(), "area": area.strip(), "waste_type": waste_type,
                "quantity": quantity, "notes": notes.strip(), "status": "Pending (demo)"
            }])
            pd.concat([req, row], ignore_index=True).to_csv(REQUEST_FILE, index=False)
            st.success("Request saved in the local demo register.")
    requests = load_data(REQUEST_FILE)
    if not requests.empty:
        st.markdown("#### Submitted requests")
        st.dataframe(requests.sort_values("timestamp", ascending=False), use_container_width=True)
        st.download_button("Download requests CSV", requests.to_csv(index=False).encode("utf-8"),
                           "smartwaste_collection_requests.csv", "text/csv")

elif page == "About Project":
    st.subheader("About SmartWaste AI")
    st.write("SmartWaste AI is a software prototype for helping people understand waste categories and basic segregation practices.")
    st.markdown("""
    **Core modules**
    - Image-based waste category suggestion using OpenAI CLIP (zero-shot image classification).
    - Disposal guidance for common waste categories.
    - Dashboard based on detections recorded in this app.
    - Demo collection-request register.

    **Technology stack**
    - Python and Streamlit
    - Hugging Face Transformers + CLIP
    - Pillow, Pandas and Plotly
    - CSV files for lightweight local storage

    **Limitations**
    - The model may confuse mixed, dirty, small, or unfamiliar items.
    - A similarity score is not a calibrated probability or verified accuracy.
    - Disposal rules vary by city and waste collector. Confirm local instructions.
    - Collection requests are stored locally for demonstration only; no real pickup is arranged.
    """)
    st.info("For the hackathon demo, test the model on multiple examples, record incorrect predictions, and explain what you would improve with a locally trained dataset.")

st.divider()
st.caption("SmartWaste AI • Prototype for waste awareness and segregation. Follow your local municipal waste rules.")
