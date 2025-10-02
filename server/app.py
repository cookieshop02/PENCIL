from flask import Flask, request, send_file, send_from_directory
import cv2
import numpy as np
import tempfile
import os

app = Flask(__name__, static_folder='../static')

@app.route('/')
def home():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['image']
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp:
        file.save(temp.name)
        img = cv2.imread(temp.name)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_invert = cv2.bitwise_not(img_gray)
        blur = cv2.GaussianBlur(img_invert, (21, 21), 0)
        invertedblur = cv2.bitwise_not(blur)
        sketch = cv2.divide(img_gray, invertedblur, scale=200.0)
        sketch_path = temp.name.replace('.jpg', '_sketch.jpg')
        cv2.imwrite(sketch_path, sketch)
        return send_file(sketch_path, mimetype='image/jpeg')

if __name__ == '__main__':
    app.run(debug=True)