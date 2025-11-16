# FER2013 training script (image-based) - skeleton for transfer learning with Keras
import argparse
import tensorflow as tf
from tensorflow.keras import layers, models
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_fer_csv(csv_path):
    # Expects Kaggle FER2013 CSV format with 'emotion','pixels','Usage'
    df = pd.read_csv(csv_path)
    X = []
    y = []
    for _, row in df.iterrows():
        pixels = np.fromstring(row['pixels'], sep=' ', dtype=np.uint8)
        img = pixels.reshape(48,48)
        X.append(img)
        y.append(row['emotion'])
    X = np.stack(X)
    X = np.expand_dims(X, -1)
    return X, np.array(y)

def build_model():
    base = tf.keras.applications.MobileNetV2(input_shape=(48,48,3), include_top=False, weights=None, pooling='avg')
    inp = layers.Input(shape=(48,48,1))
    x = layers.Concatenate()([inp, inp, inp])  # replicate channels
    x = base(x)
    x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(7, activation='softmax')(x)
    model = models.Model(inp, out)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_csv', default='data/fer2013.csv')
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()

    X, y = load_fer_csv(args.data_csv)
    X = X.astype('float32') / 255.0
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)
    model = build_model()
    model.fit(X_train, y_train, validation_data=(X_val,y_val), epochs=args.epochs, batch_size=64)
    model.save('models/cnn_emotion.h5')
    print('Saved models/cnn_emotion.h5')

if __name__ == '__main__':
    main()
