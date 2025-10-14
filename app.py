import streamlit as st
import joblib

# Load the pre-trained model and vectorizer
model = joblib.load('xgb_emotion_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Define the emotion mapping (update according to your dataset)
emotion_map = {
    0: "Joy",
    1: "Sadness",
    2: "Anger",
    3: "Fear",
    4: "Love",
    5: "Surprise"
}

# Streamlit UI
st.set_page_config(page_title="Text Emotion Detector", page_icon="😊", layout="centered")

st.title("🎭 Text Emotion Detection App")
st.write("Enter a sentence below, and the model will predict the **emotion** it expresses!")

# Text input from user
user_input = st.text_area("Enter your text:", placeholder="Type something like 'I am so happy today!'")

# Predict emotion
if st.button("🔍 Predict Emotion"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # Vectorize the input text
        text_vectorized = vectorizer.transform([user_input])
        
        # Predict emotion
        prediction = model.predict(text_vectorized)
        predicted_emotion = emotion_map.get(prediction[0], "Unknown")

        # Display result
        st.success(f"**Predicted Emotion:** {predicted_emotion}")

        # Optionally show probabilities (if supported by model)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(text_vectorized)[0]
            emotion_probs = {emotion_map[i]: round(prob, 3) for i, prob in enumerate(proba)}
            st.subheader("🔢 Prediction Probabilities:")
            st.json(emotion_probs)

# Footer
st.markdown("---")
st.caption("Developed with ❤️ using Streamlit and XGBoost")
