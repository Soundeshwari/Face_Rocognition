# Simple training script template for a landmark-based MLP.
# You need a dataset of (landmark_vector, label) pairs to run this.
import argparse
import numpy as np
from tensorflow import keras
from sklearn.model_selection import train_test_split

LABELS = ['angry','disgust','fear','happy','sad','surprise','neutral']

def load_data(npz_path):
    # expect a .npz with 'X' and 'y' arrays
    data = np.load(npz_path)
    return data['X'], data['y']

def build_model(input_dim):
    from tensorflow.keras import layers, Model, Input
    inp = Input(shape=(input_dim,))
    x = layers.Dense(256, activation='relu')(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(len(LABELS), activation='softmax')(x)
    model = Model(inp, out)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_npz', default='data/landmarks_dataset.npz', help='NPZ with X,y')
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    X, y = load_data(args.data_npz)
    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True)+1e-6)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)
    model = build_model(X.shape[1])
    model.fit(X_train, y_train, validation_data=(X_val,y_val), epochs=args.epochs, batch_size=64)
    model.save('models/landmark_mlp.h5')
    print('Saved models/landmark_mlp.h5')

if __name__ == '__main__':
    main()
