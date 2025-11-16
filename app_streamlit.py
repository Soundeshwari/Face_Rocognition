import streamlit as st
from src.inference import EmotionPredictor
import cv2
from PIL import Image
import numpy as np

st.set_page_config(page_title='Face Emotion Recognition', layout='wide')
st.title('Face Emotion Recognition - Demo')

predictor = EmotionPredictor()

st.sidebar.title("Options")
mode = st.sidebar.radio("Input mode", ["Webcam (requires browser support)", "Upload Image"])

if mode == "Upload Image":
    uploaded = st.file_uploader("Upload an image", type=['png','jpg','jpeg'])
    if uploaded:
        img = Image.open(uploaded).convert('RGB')
        st.image(img, caption='Uploaded image', use_column_width=True)
        res = predictor.predict_pil(img)
        st.write("Predictions:")
        st.json(res)
        st.markdown(f"**Top:** {res['top_label']} ({res['top_conf']:.2f})")
else:
    run_cam = st.checkbox("Run webcam", value=False)
    placeholder = st.empty()
    if run_cam:
        stframe = st.empty()
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                st.warning('Cannot access webcam.')
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = predictor.predict_ndarray(frame)
            # draw a simple overlay
            display = frame.copy()
            if res.get('box') is not None:
                x1,y1,x2,y2 = res['box']
                cv2.rectangle(display, (x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(display, f"{res['top_label']} {res['top_conf']:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
            stframe.image(display, channels='RGB', use_column_width=True)
            if st.button('Stop webcam'):
                break
        cap.release()
