from flask import Flask, render_template, request
import os
import uuid
import cv2
import numpy as np
import pandas as pd

from skimage.feature import graycomatrix, graycoprops
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import CategoricalNB

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
ALLOWED_EXT = {'png', 'jpg', 'jpeg'}


# Utility
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXT

def save_image(image, suffix):
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filename = f"{uuid.uuid4()}_{suffix}.png"
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    cv2.imwrite(path, image)
    return path

# DASHBOARD
@app.route('/')
def home():
    return render_template('index.html')

# TUGAS 1 – GLCM
@app.route('/tugas1')
def tugas1_index():
    return render_template('tugas1/index.html')

@app.route('/tugas1/process', methods=['POST'])
def tugas1_process():
    file = request.files['image']
    if not file or not allowed_file(file.filename):
        return render_template('tugas1/index.html', error="File harus berupa gambar PNG/JPG!")

    path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(path)

    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0,0]
    correlation = graycoprops(glcm, 'correlation')[0,0]
    energy = graycoprops(glcm, 'energy')[0,0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0,0]

    return render_template(
        'tugas1/result.html',
        filename=file.filename,
        contrast=round(float(contrast),4),
        correlation=round(float(correlation),4),
        energy=round(float(energy),4),
        homogeneity=round(float(homogeneity),4)
    )

# TUGAS 2 – KNN
@app.route('/tugas2', methods=['GET','POST'])
def tugas2_index():
    if request.method == 'POST':
        file = request.files['image']
        if not file or not allowed_file(file.filename):
            return render_template('tugas2/index.html', error="File harus berupa gambar PNG/JPG!")

        sampling_factor = int(request.form['sampling_factor'])
        quant_levels = int(request.form['quant_levels'])

        path = os.path.join(app.config['UPLOAD_FOLDER'], str(uuid.uuid4()) + ".png")
        file.save(path)

        img = cv2.imread(path,0)
        sampled = img[::sampling_factor, ::sampling_factor]
        sampled_resized = cv2.resize(sampled, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        quant_step = 256 // quant_levels
        quant_img = (img // quant_step) * quant_step
        final_img = (sampled_resized // quant_step) * quant_step

        return render_template(
            "tugas2/index.html",
            original=path,
            sampling=save_image(sampled_resized,"sampling"),
            quant=save_image(quant_img,"quant"),
            final=save_image(final_img,"final")
        )

    return render_template('tugas2/index.html')

# TUGAS 3 – Decision Tree
@app.route('/tugas3')
def tugas3_index():
    return render_template('tugas3/index.html')

@app.route('/tugas3/process', methods=['POST'])
def tugas3_process():
    file = request.files.get('dataset')
    if not file or not file.filename.lower().endswith('.csv'):
        return render_template('tugas3/error.html', message="File harus berupa CSV!")

    try:
        df = pd.read_csv(file)
        if df.shape[1] < 2:
            return render_template('tugas3/error.html', message="Dataset harus minimal 2 kolom")

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(numeric_cols) < 2:
            X = df.iloc[:, :-1]
            y = df.iloc[:, -1]
            target_col = df.columns[-1]
        else:
            target_col = numeric_cols[-1]
            X = df[numeric_cols].drop(columns=[target_col])
            y = df[target_col]

        for col in X.columns:
            if X[col].dtype == object:
                X[col] = LabelEncoder().fit_transform(X[col])
        if y.dtype == object:
            y = LabelEncoder().fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
        model = DecisionTreeClassifier()
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)

        return render_template(
            'tugas3/result.html',
            accuracy=round(float(accuracy),4),
            columns=list(X.columns),
            preview=df.head().to_dict(orient='records'),
            target_col=target_col
        )
    except Exception as e:
        return render_template('tugas3/error.html', message=f"Dataset tidak dapat diproses. Detail: {str(e)}")

# TUGAS 4 – Naive Bayes
@app.route('/tugas4')
def tugas4_index():
    return render_template('tugas4/index.html')

# Proses dataset CSV (POST dari halaman upload)
@app.route('/tugas4/process_dataset', methods=['POST'])
def tugas4_process_dataset():
    file = request.files.get('dataset')
    if not file or not file.filename.lower().endswith('.csv'):
        return render_template('tugas4/error.html', message="File harus berupa CSV!")

    path = 'static/uploads/tugas4_dataset.csv'
    file.save(path)

    try:
        df = pd.read_csv(path)
        if df.shape[1] < 2:
            return render_template('tugas4/error.html', message="Dataset harus minimal 2 kolom")
    except Exception as e:
        return render_template('tugas4/error.html', message=f"Dataset tidak dapat dibaca. Detail: {str(e)}")

    feature_cols = list(df.columns[:-1])
    target_col = df.columns[-1]
    return render_template('tugas4/predict.html', feature_cols=feature_cols, target_col=target_col)

# Proses prediksi (POST dari halaman predict)
@app.route('/tugas4/process_predict', methods=['POST'])
def tugas4_process_predict():
    try:
        path = 'static/uploads/tugas4_dataset.csv'
        df = pd.read_csv(path)

        encoders = {}
        for col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le

        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        model = CategoricalNB()
        model.fit(X, y)

        input_data = []
        original = {}
        for col in X.columns:
            if col not in request.form:
                return render_template('tugas4/error.html', message=f"Kolom '{col}' tidak ditemukan pada input.")
            val = request.form[col]
            original[col] = val
            if val not in encoders[col].classes_:
                return render_template('tugas4/error.html', message=f"Nilai '{val}' tidak sesuai dengan dataset untuk kolom '{col}'.")
            encoded_val = encoders[col].transform([val])[0]
            input_data.append(encoded_val)

        pred_encoded = model.predict([input_data])[0]
        pred_label = encoders[df.columns[-1]].inverse_transform([pred_encoded])[0]

        return render_template('tugas4/result.html', input_data=original, result=pred_label)

    except Exception as e:
        return render_template('tugas4/error.html', message=f"Terjadi kesalahan: {str(e)}")

# RUN APP
if __name__ == "__main__":
    app.run(debug=True)
