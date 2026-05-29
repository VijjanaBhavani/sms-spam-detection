import streamlit as st
import pickle
model=pickle.load(open("model.pkl","rb"))
feature_extraction=pickle.load(open("feature_extraction.pkl","rb"))
st.title("SMS Spam Detection App")
input_message=st.text_area("Enter your SMS:")
if st.button("Predict"):
    input_features=feature_extraction.transform([input_message])
    prediction=model.predict(input_features)
    if prediction[0]==1:
        st.success("HAM (not spam)")
    else:
        st.error("SPAM Message")