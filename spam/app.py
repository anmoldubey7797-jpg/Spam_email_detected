import streamlit as st
import joblib
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="Spam Email Classifier",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS for Styling ---
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    font-weight: bold;
    color: #004d40;
    text-align: center;
    margin-bottom: 0.5em;
    text-shadow: 2px 2px 4px #ccc;
}
.sub-header {
    font-size: 1.25rem;
    text-align: center;
    color: #555;
    margin-bottom: 2em;
}
.stTextArea label {
    font-size: 1.2rem;
    font-weight: 600;
    color: #333;
}
.stButton>button {
    font-size: 1.1rem;
    font-weight: bold;
    color: white;
    background-color: #2e7d32;
    border: none;
    border-radius: 8px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    transition: all 0.3s ease;
}
.stButton>button:hover {
    background-color: #1b5e20;
    transform: scale(1.05);
}
.stAlert {
    border-radius: 10px;
    padding: 1rem;
}
.st-emotion-cache-1r65j0p {
    background-color: #f9f9f9;
    padding: 2rem;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
}
</style>
""", unsafe_allow_html=True)

# --- Load Model and Vectorizer (cached for performance) ---
@st.cache_resource
def load_resources():
    try:
        vectorizer = joblib.load("tfidf_vectorizer.pkl")
        model = joblib.load("spam_classifier_model.pkl")
        return vectorizer, model
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please ensure 'tfidf_vectorizer.pkl' and 'spam_classifier_model.pkl' are in the same directory.")
        st.stop()

vectorizer, model = load_resources()

# --- Main App Layout ---
st.markdown("<h1 class='main-header'>📧 Spam Email Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>A smart tool to detect junk mail and keep your inbox clean.</p>", unsafe_allow_html=True)

# --- Sidebar for additional info ---
with st.sidebar:
    st.header("About this App")
    st.info("This application uses a machine learning model to classify emails as either 'Spam' or 'Ham' (not spam) based on their text content.")
    st.image("https://placehold.co/400x200/5E81AC/FFFFFF?text=Machine+Learning+Model")
    st.markdown("---")
    st.markdown("### How it Works")
    st.markdown("1. The app loads a pre-trained `TfidfVectorizer` and a classification model.")
    st.markdown("2. When you submit text, the `TfidfVectorizer` converts it into a numerical feature vector.")
    st.markdown("3. This vector is fed into the model, which makes a prediction.")
    st.markdown("4. The result (`Spam` or `Ham`) is displayed on the screen.")

# --- Interactive Input and Classification Section ---
with st.form(key='email_form'):
    st.markdown("### ✍️ **Paste your email text here:**")
    email_text = st.text_area(
        "Email Content",
        height=250,
        placeholder="e.g., 'Congratulations! You've won a free prize. Click here now!'"
    )
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        clear_button = st.form_submit_button("🗑️ Clear Text")
    with col2:
        classify_button = st.form_submit_button("🔍 Classify Email")
        
    if classify_button:
        if not email_text.strip():
            st.warning("⚠️ Please enter some text to classify.")
        else:
            with st.spinner('Analyzing email content...'):
                # Simulate a brief processing delay
                time.sleep(1)
                
                # --- The Progress Bar Effect ---
                progress_bar = st.progress(0)
                for percent_complete in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(percent_complete + 1)
                progress_bar.empty()
                
                try:
                    # Transform and predict
                    vect_text = vectorizer.transform([email_text])
                    prediction = model.predict(vect_text)[0]

                    # Display the result in a collapsible expander for a cleaner look
                    with st.expander("Classification Result", expanded=True):
                        if prediction == "spam":
                            st.error("🚨 This email is classified as **SPAM**!")
                            st.markdown("This looks like an unsolicited or potentially malicious message. Be cautious!")
                            st.image("https://placehold.co/400x200/F44336/FFFFFF?text=SPAM+Detected", caption="Spam detected!")
                        else:
                            st.success("✅ This email is classified as **HAM** (Not Spam).")
                            st.balloons()
                            st.markdown("This appears to be a legitimate and safe email.")
                            st.image("https://placehold.co/400x200/4CAF50/FFFFFF?text=Safe+Email")
                            
                except Exception as e:
                    st.exception(f"An error occurred during classification: {e}")
    
    if clear_button:
        # Replaces the old deprecated function with the new one
        st.rerun()