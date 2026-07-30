import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ============================================================
# Custom layers (harus sama persis dengan yang dipakai saat training,
# supaya model.keras bisa dimuat kembali)
# ============================================================
class NumericalFeatureTokenizer(layers.Layer):
    def __init__(self, n_features, d_token, **kwargs):
        super().__init__(**kwargs)
        self.n_features = n_features
        self.d_token = d_token

    def build(self, input_shape):
        self.weight = self.add_weight(
            name='weight', shape=(self.n_features, self.d_token),
            initializer='glorot_uniform', trainable=True
        )
        self.bias = self.add_weight(
            name='bias', shape=(self.n_features, self.d_token),
            initializer='zeros', trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        x = tf.expand_dims(inputs, axis=-1)
        return x * self.weight + self.bias

    def get_config(self):
        config = super().get_config()
        config.update({'n_features': self.n_features, 'd_token': self.d_token})
        return config


class CLSToken(layers.Layer):
    def __init__(self, d_token, **kwargs):
        super().__init__(**kwargs)
        self.d_token = d_token

    def build(self, input_shape):
        self.cls = self.add_weight(
            name='cls', shape=(1, 1, self.d_token),
            initializer='zeros', trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        return tf.tile(self.cls, [tf.shape(inputs)[0], 1, 1])

    def get_config(self):
        config = super().get_config()
        config.update({'d_token': self.d_token})
        return config


def binary_f1_score(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred >= 0.5, tf.float32)
    tp = tf.reduce_sum(y_true * y_pred)
    fp = tf.reduce_sum((1.0 - y_true) * y_pred)
    fn = tf.reduce_sum(y_true * (1.0 - y_pred))
    precision = tp / (tp + fp + keras.backend.epsilon())
    recall = tp / (tp + fn + keras.backend.epsilon())
    return 2.0 * precision * recall / (precision + recall + keras.backend.epsilon())


CUSTOM_OBJECTS = {
    'NumericalFeatureTokenizer': NumericalFeatureTokenizer,
    'CLSToken': CLSToken,
    'binary_f1_score': binary_f1_score,
}


# ============================================================
# Load model & preprocessing artifacts (sekali saja, di-cache)
# ============================================================
@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(
        'model.keras', custom_objects=CUSTOM_OBJECTS, safe_mode=False
    )
    scaler_z = joblib.load('scaler_z.pkl')
    scaler_minmax = joblib.load('scaler_minmax.pkl')
    gender_encoder = joblib.load('gender_encoder.pkl')
    feature_config = joblib.load('feature_config.pkl')
    return model, scaler_z, scaler_minmax, gender_encoder, feature_config


model, scaler_z, scaler_minmax, gender_encoder, feature_config = load_artifacts()

z_score_cols = feature_config['z_score_cols']
min_max_cols = feature_config['min_max_cols']
numerical_features = feature_config['numerical_features']
categorical_features = feature_config['categorical_features']
threshold = feature_config['threshold']


# ============================================================
# Preprocessing input (harus identik dengan transform_fold di notebook)
# ============================================================
def transform_input(df_input):
    df_out = df_input.copy()
    df_out[z_score_cols] = scaler_z.transform(df_input[z_score_cols])
    df_out[min_max_cols] = scaler_minmax.transform(df_input[min_max_cols])
    df_out['Gender'] = gender_encoder.transform(df_input['Gender']).astype('int32')
    return df_out[numerical_features + categorical_features]


def make_model_inputs(df_processed):
    model_inputs = {
        feature: df_processed[feature].to_numpy(dtype='float32').reshape(-1, 1)
        for feature in numerical_features
    }
    model_inputs['Gender'] = df_processed['Gender'].to_numpy(dtype='int32').reshape(-1, 1)
    return model_inputs


# ============================================================
# UI
# ============================================================
st.set_page_config(page_title="Prediksi Risiko Fatigue Atlet", page_icon="🏃", layout="centered")

st.title("🏃 Prediksi Risiko Fatigue Atlet")
st.caption(
    "Prototipe berbasis model FT-Transformer, dilatih pada dataset "
    "AFR-1000 (Athlete Fatigue Risk Dataset)."
)

st.divider()
st.subheader("Data Demografis")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (tahun)", min_value=15, max_value=60, value=25)
with col2:
    gender = st.selectbox("Gender", options=list(gender_encoder.classes_))

st.subheader("Beban Latihan (Training Load)")
col1, col2, col3 = st.columns(3)
with col1:
    training_hours = st.number_input("Training Hours (jam/minggu)", min_value=0.0, max_value=40.0, value=10.0, step=0.5)
with col2:
    training_intensity = st.slider("Training Intensity (1-10)", min_value=1, max_value=10, value=5)
with col3:
    rpe = st.slider("RPE - Borg Scale (6-20)", min_value=6, max_value=20, value=13)

st.subheader("Fisiologis")
col1, col2 = st.columns(2)
with col1:
    resting_hr = st.number_input("Resting Heart Rate (bpm)", min_value=30.0, max_value=100.0, value=60.0)
    lactate = st.number_input("Lactate Level (mmol/L)", min_value=0.0, max_value=20.0, value=2.0, step=0.1)
    cortisol = st.number_input("Cortisol Level (µg/dL)", min_value=0.0, max_value=30.0, value=12.0, step=0.1)
with col2:
    hr_recovery = st.number_input("Heart Rate Recovery (bpm)", min_value=0.0, max_value=60.0, value=20.0)
    hrv = st.number_input("HRV (ms)", min_value=0.0, max_value=200.0, value=60.0)

st.subheader("Pemulihan (Recovery)")
col1, col2, col3 = st.columns(3)
with col1:
    sleep_hours = st.number_input("Sleep Hours", min_value=0.0, max_value=12.0, value=7.0, step=0.5)
    hydration = st.slider("Hydration Level (1-5)", min_value=1, max_value=5, value=3)
with col2:
    sleep_quality = st.slider("Sleep Quality (1-10)", min_value=1, max_value=10, value=7)
    protein_intake = st.number_input("Protein Intake (g/kg berat badan)", min_value=0.0, max_value=5.0, value=1.5, step=0.1)
with col3:
    muscle_soreness = st.slider("Muscle Soreness (1-10)", min_value=1, max_value=10, value=3)

st.divider()

if st.button("🔍 Prediksi Risiko Fatigue", use_container_width=True):
    input_dict = {
        'Age': age,
        'Gender': gender,
        'Training_Hours': training_hours,
        'Training_Intensity': training_intensity,
        'RPE': rpe,
        'Resting_HeartRate': resting_hr,
        'HeartRate_Recovery': hr_recovery,
        'Lactate_Level': lactate,
        'HRV': hrv,
        'Cortisol_Level': cortisol,
        'Sleep_Hours': sleep_hours,
        'Sleep_Quality': sleep_quality,
        'Muscle_Soreness': muscle_soreness,
        'Hydration_Level': hydration,
        'Protein_Intake': protein_intake,
    }

    df_input = pd.DataFrame([input_dict])
    df_processed = transform_input(df_input)
    model_inputs = make_model_inputs(df_processed)

    probability = float(model.predict(model_inputs, verbose=0).ravel()[0])
    label = "Fatigued" if probability >= threshold else "Normal"

    st.divider()
    if label == "Fatigued":
        st.error(f"⚠️ Prediksi: **{label}** (probabilitas risiko fatigue: {probability:.1%})")
    else:
        st.success(f"✅ Prediksi: **{label}** (probabilitas risiko fatigue: {probability:.1%})")

    st.progress(probability)
    st.caption(f"Ambang batas klasifikasi (threshold): {threshold}")
