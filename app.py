import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from PIL import Image
import io
from tensorflow.keras.models import load_model

model = load_model('handwritten_model_char_arabic.h5')

label_to_char = {
    1: "ا", 2: "ب", 3: "ت", 4: "ث", 5: "ج", 6: "ح", 7: "خ", 8: "د", 9: "ذ",
    10: "ر", 11: "ز", 12: "س", 13: "ش", 14: "ص", 15: "ض", 16: "ط", 17: "ظ",
    18: "ع", 19: "غ", 20: "ف", 21: "ق", 22: "ك", 23: "ل", 24: "م", 25: "ن",
    26: "هـ", 27: "و", 28: "ي"
}

def predict_image(img):
    img = img.resize((32, 32))
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 32, 32, 1)
    pred = model.predict(img_array)
    label_idx = np.argmax(pred)
    return label_to_char[label_idx + 1]

#app
st.set_page_config(page_title="Handwritten Character Recognition", layout="centered")
st.title("Interactive Handwritten Character Recognition")

st.subheader("Draw a character here")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=10,
    stroke_color="white",
    background_color="black",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("Process Drawing"):
    if canvas_result.image_data is not None:
        img_array = np.uint8(canvas_result.image_data[:, :, :3])
        img_gray = np.max(img_array, axis=2)
        img = Image.fromarray(img_gray)

        predicted_letter = predict_image(img)
        st.success(f"Predicted Arabic letter: {predicted_letter}")

        img_display = img.resize((140, 140))
        st.image(img_display, caption="Your drawing")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        byte_im = buf.getvalue()

        st.download_button(
            label="Download Drawing",
            data=byte_im,
            file_name="drawing.png",
            mime="image/png"
        )
    else:
        st.warning("Please draw a character first!")
