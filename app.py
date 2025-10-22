import streamlit as st
import base64
import os
from dotenv import load_dotenv
from groq import Groq
import tempfile
from gtts import gTTS

# Load environment variables
load_dotenv()

# Configure Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Prompt template
sample_prompt = """You are a medical practictioner and an expert in analyzing medical related images working for a very reputed hospital. 
You will be provided with images and you need to identify the anomalies, any disease or health issues. 
You need to generate the result in detailed manner. Write all the findings, next steps, recommendation, etc. 
You only need to respond if the image is related to a human body and health issues. 
You must have to answer but also write a disclaimer saying that "Consult with a Doctor before making any decisions".

Remember, if certain aspects are not clear from the image, it's okay to state 'Unable to determine based on the provided image.'

Now analyze the image and answer the above questions in the same structured manner defined above."""

# Initialize session state
if 'uploaded_file' not in st.session_state:
    st.session_state.uploaded_file = None
if 'result' not in st.session_state:
    st.session_state.result = None

# Encode image to base64
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

# Call Groq Vision Model
def call_groq_model_for_analysis(filename: str, sample_prompt=sample_prompt):
    base64_image = encode_image(filename)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": sample_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}",
                        "detail": "high"
                    }
                }
            ]
        }
    ]

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",  # Vision + Text model
        messages=messages,
        max_tokens=1500
    )

    return response.choices[0].message.content

# ELI5 Simplified Explanation
def chat_eli(query):
    eli5_prompt = "You have to explain the below piece of information to a five years old.\n" + query
    response = client.chat.completions.create(
        model="groq/llama-3.1-70b-versatile",
        messages=[{"role": "user", "content": eli5_prompt}],
        max_tokens=800
    )
    return response.choices[0].message.content

# Convert text to speech (browser-playable)
def play_analysis_voice(text):
    tts = gTTS(text=text, lang='en')
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp_file.close()  # Ensure file is closed before streaming
    tts.save(tmp_file.name)
    st.audio(tmp_file.name, format="audio/mp3")

# Streamlit UI
st.title(" Medical Help using Groq Multimodal LLM with Voice")

with st.expander("About this App"):
    st.write("Upload an image to get a medical-style analysis from Groq's multimodal LLM, and optionally listen to it.")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

# Temporary file handling
if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        st.session_state['filename'] = tmp_file.name

    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)

# Analyze button
if st.button('Analyze Image'):
    if 'filename' in st.session_state and os.path.exists(st.session_state['filename']):
        st.session_state['result'] = call_groq_model_for_analysis(st.session_state['filename'])
        st.markdown(st.session_state['result'], unsafe_allow_html=True)
        os.unlink(st.session_state['filename'])  # cleanup temp file

# Voice narration for full analysis
if 'result' in st.session_state and st.session_state['result']:
    if st.button(" Read Analysis Aloud"):
        play_analysis_voice(st.session_state['result'])

# ELI5 explanation
if 'result' in st.session_state and st.session_state['result']:
    st.info("You can also get a simplified explanation (ELI5).")
    if st.radio("Explain Like I'm 5", ('No', 'Yes')) == 'Yes':
        simplified_explanation = chat_eli(st.session_state['result'])
        st.markdown(simplified_explanation, unsafe_allow_html=True)
        if st.button("Read Simplified Version Aloud"):
            play_analysis_voice(simplified_explanation)
