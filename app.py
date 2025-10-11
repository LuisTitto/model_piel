from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array
from PIL import Image
import numpy as np
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'


app = Flask(__name__)

# Cargar el modelo
MODEL_PATH = "modelo_cnn_ham10000.h5"
model = load_model(MODEL_PATH)

# Clases
class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
mel_index = class_names.index('mel')


@app.route('/', methods=['GET'])
def home():
    return jsonify({"message": "API CNN HAM10000 funcionando correctamente 🚀"})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Verificar que se envíe un archivo
        if 'file' not in request.files:
            return jsonify({"error": "Debes enviar una imagen con la clave 'file'"}), 400

        file = request.files['file']

        # Abrir imagen como PIL
        img = Image.open(file.stream).convert("RGB")

        # 🔹 PREPROCESAMIENTO EXACTO como Gradio
        img = img.resize((64, 64))
        x = np.array(img) / 255.0
        x = np.expand_dims(x, axis=0)

        # Predicción
        probs = model.predict(x)[0]
        melanoma_prob = probs[mel_index] * 100

        # Clasificación
        if melanoma_prob <= 45.99:
            estado = "NEGATIVO"
            mensaje = "LA IMAGEN FUE EVALUADA CORRECTAMENTE (NEGATIVO)"
        else:
            estado = "POSITIVO"
            mensaje = "LA IMAGEN FUE EVALUADA CORRECTAMENTE COMO (POSITIVO) - ACUDIR A UN CENTRO ESPECIALIZADO"

        return jsonify({
            "probabilidad": round(float(melanoma_prob), 2),
            "estado": estado,
            "mensaje": mensaje
        })

    except Exception as e:
        return jsonify({"error": f"Error procesando imagen: {str(e)}"}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
