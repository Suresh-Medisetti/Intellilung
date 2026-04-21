import os
import cv2
from flask import Flask, request, render_template, send_from_directory
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

app = Flask(__name__)
app.secret_key = 'hii'

classes = ['Normal', 'Pneumonia-Bacterial', 'Pneumonia-Viral']

# Load the models here
mobilenet_model = load_model('mobilenet.h5')
efficientnet_model = load_model('ef_netmodel.h5')
hybrid_model = load_model('lstm+mobilenet.h5')


def prepare_image(img_path, target_size=(224, 224)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = mobilenet_preprocess(img_array)
    return img_array
def preprocess_efficientnet(image_path):
    """
    Preprocess the image for EfficientNet model.
    Extract features and reduce output to 1024 dimensions if needed.
    """
    img = image.load_img(image_path, target_size=(224, 224))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = efficientnet_preprocess(img)

    # Load EfficientNet (include_top=False to extract features)
    efficientnet_base = EfficientNetB0(weights='imagenet', include_top=False)
    
    # Feature extractor
    feature_extractor = tf.keras.models.Model(
        inputs=efficientnet_base.input,
        outputs=tf.keras.layers.GlobalAveragePooling2D()(efficientnet_base.output)
    )
    
    # Extract features
    features = feature_extractor.predict(img)

    # Reduce features to 1024 (if classifier expects 1024)
    features = tf.keras.layers.Dense(1024, activation='relu')(features)
    
    return features



def preprocess_hybrid(image_path):
    img = image.load_img(image_path, target_size=(224, 224))
    img = image.img_to_array(img)
    img_mobilenet = mobilenet_preprocess(np.expand_dims(img, axis=0))
    img_efficientnet = efficientnet_preprocess(np.expand_dims(img, axis=0))
    return img_mobilenet, img_efficientnet

@app.route('/upload/<filename>')
def send_image(filename):
    return send_from_directory("images", filename)

@app.route("/upload", methods=["POST", "GET"])
def upload():
    m = int(request.form["alg"])
    myfile = request.files['file']
    fn = myfile.filename
    mypath = os.path.join('images/', fn)
    myfile.save(mypath)

  
    if m == 1:
        test_image = prepare_image(mypath)
        model = mobilenet_model
        acc = 90
    elif m == 2:
        test_image = preprocess_efficientnet(mypath)
        model = efficientnet_model
        acc = 80
    elif m == 3:
        test_image = prepare_image(mypath)
        model = hybrid_model
        acc = 92
        # test_image_mobilenet, test_image_efficientnet = preprocess_hybrid(mypath)
        # pred_mobilenet = mobilenet_model.predict(test_image_mobilenet)
        # pred_efficientnet = efficientnet_model.predict(test_image_efficientnet)
        # combined_pred = (pred_mobilenet + pred_efficientnet) / 2
        # prediction = classes[np.argmax(combined_pred)]
        # return render_template("index.html", text=prediction, image_name=fn)
    else:
        return "Invalid model option."

    result = model.predict(test_image)
    prediction = classes[np.argmax(result)]
    return render_template("prediction.html", text=prediction, image_name=fn, acc=acc)

@app.route('/')
def index():
    return render_template("index.html")

if __name__ == '__main__':
    app.run(debug=True)
