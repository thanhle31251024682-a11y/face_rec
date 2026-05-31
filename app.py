import gradio as gr
import numpy as np
import json
import tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model("face_model.h5")
with open("class_labels.json", "r", encoding="utf-8") as f:
    class_labels = json.load(f)

IMG_SIZE = 128
CONFIDENCE_THRESHOLD = 0.40  # Hạ xuống 40%

def predict(image):
    if image is None:
        return "Chưa có ảnh", {}
    
    img = Image.fromarray(image).resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    
    predictions = model.predict(img_array)[0]
    confidence = float(np.max(predictions))
    predicted_index = str(np.argmax(predictions))
    predicted_name = class_labels.get(predicted_index, "Không rõ")
    
    # Luôn hiện % tất cả mọi người
    result = {class_labels[idx]: float(predictions[int(idx)]) 
              for idx in class_labels}
    
    if confidence >= CONFIDENCE_THRESHOLD:
        return f"✅ {predicted_name} ({confidence*100:.1f}%)", result
    else:
        return f"❌ Không chắc - có thể là {predicted_name} ({confidence*100:.1f}%)", result

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(sources=["webcam", "upload"], label="📷 Chụp hoặc Upload"),
    outputs=[
        gr.Text(label="👤 Kết quả"),
        gr.Label(label="📊 % từng người", num_top_classes=10)  # Hiện top 10
    ],
    title="🎓 Face Recognition - Lớp T2",
    description="Chụp ảnh hoặc upload để nhận diện",
    theme=gr.themes.Soft()
)

demo.launch()
