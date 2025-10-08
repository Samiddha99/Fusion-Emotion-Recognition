import inspect
import os
import numpy as np
import librosa
import cv2
from moviepy import VideoFileClip
from pathlib import Path
from mtcnn.mtcnn import MTCNN
import tensorflow as tf
from keras.utils import Sequence, to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from keras.models import Model
from keras.applications import ResNet50
from keras.layers import Layer, Input, TimeDistributed, GlobalAveragePooling1D, Average, Bidirectional, LSTM, Dropout, Flatten, Attention, Conv1D, MaxPooling1D, MaxPooling2D, BatchNormalization, Conv2D, GlobalAveragePooling2D, Concatenate, Dense
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


# ************************************ Define Model *********************************

# class AttentionWithWeights(Layer):
#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         self.attention = tf.keras.layers.Attention(use_scale=True)

#     def call(self, inputs):
#         query, value = inputs
#         context = self.attention([query, value])
#         # Calculate attention scores explicitly
#         scores = tf.matmul(query, value, transpose_b=True)
#         scores = tf.nn.softmax(scores, axis=-1)
#         return context, scores
    
# class AttentionWithScores(Layer):
#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         self.att = Attention(use_scale=True)

#     def call(self, inputs):
#         query, value = inputs
#         context = self.att([query, value])  # output = context vector
#         # Compute attention scores manually
#         scores = tf.matmul(query, value, transpose_b=True)
#         scores = tf.nn.softmax(scores, axis=-1)
#         return context, scores

class BahdanauAttention(Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.W = Dense(units)    # project each time-step
        self.V = Dense(1)        # produce scalar score for each time-step

    def call(self, values):  # values shape: (batch, time, features)
        # score each time step: (batch, time, 1)
        score = self.V(tf.nn.tanh(self.W(values)))
        # attention weights over time: (batch, time)
        attention_weights = tf.nn.softmax(score, axis=1)
        attention_weights = tf.squeeze(attention_weights, -1)
        # context: weighted sum over time: (batch, features)
        context_vector = tf.reduce_sum(tf.expand_dims(attention_weights, -1) * values, axis=1)
        return context_vector, attention_weights



def build_bilstm_branch(input_shape=(None, 40)):
    inp = Input(shape=input_shape, name="mfcc_input")
    lstm_out = Bidirectional(LSTM(64, return_sequences=True))(inp)

    # Self-attention
    # att_context, att_scores = AttentionWithScores(name="mfcc_attention")([lstm_out, lstm_out])
    # Adaptive-attention
    att_context, att_scores = BahdanauAttention(units=64)(lstm_out)

    x = Dropout(0.3, name="mfcc_context")(att_context)
    x = Flatten(name="mfcc_flatten")(x)
    model= Model(inputs=inp, outputs=[x, att_scores], name="BiLSTM_MFCC")

    return model


def build_cnn_audio_branch(input_shape=(None, 64)):
    inp = Input(shape=input_shape, name="mel_spec_input")
    x = Conv1D(32, kernel_size=5, activation='relu')(inp)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)

    x = Conv1D(64, kernel_size=5, activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)

    x = Conv1D(128, kernel_size=3, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    x = Conv1D(256, kernel_size=3, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Flatten()(x)
    model = Model(inputs=inp, outputs=x, name="CNN_MelSpectrogram")

    # print("CNN_MelSpectrogram model summary:")
    # model.summary()
    return model


def build_cnn_face_branch(input_shape=(3, 224, 224, 1)):
    base_cnn = ResNet50(include_top=False, input_shape=(224, 224, 1), weights=None)
    for layer in base_cnn.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
        else:
            layer.trainable = True

    x = base_cnn.output
    x = Conv2D(256, (3,3), activation='relu')(x)
    x = BatchNormalization(momentum=0.99, epsilon=1e-5)(x)

    x = Conv2D(128, (3,3), activation='relu')(x)
    x = BatchNormalization(momentum=0.99, epsilon=1e-5)(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    # x = GlobalAveragePooling2D()(x)
    x = Flatten()(x)

    # Build CNN model (shared across frames)
    shared_cnn = Model(inputs=base_cnn.input, outputs=x, name='Shared_CNN_Face')
    # print("Shared_CNN_Face model summary:")
    # shared_cnn.summary()

    # Now apply this shared CNN to 3 input frames using TimeDistributed
    video_input = Input(shape=input_shape, name="face_frames_input")  # (3, 224, 224, 3)
    frame_features = TimeDistributed(shared_cnn)(video_input)

    # Aggregate features from 3 frames: Average pooling across time axis
    aggregated = GlobalAveragePooling1D()(frame_features)

    model =  Model(inputs=video_input, outputs=aggregated, name="CNN_Face")
    # print("CNN_Face model summary:")
    # model.summary()
    return model

def build_fusion_model(mfcc_shape, mel_shape, face_shape, num_classes=7):
    mfcc_branch = build_bilstm_branch(mfcc_shape)
    mel_branch = build_cnn_audio_branch(mel_shape)
    face_branch = build_cnn_face_branch(face_shape)

    # Merge branches
    combined = Concatenate()([mfcc_branch.output[0], mel_branch.output, face_branch.output])

    # Learnable weighted fusion (optional, using Dense layers instead of manual weights α, β, γ)
    x = Dense(512, activation='relu')(combined)
    x = Dense(256, activation='relu')(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=[mfcc_branch.input, mel_branch.input, face_branch.input], outputs=output)
    return model, mfcc_branch


# ************************************ Train Model *********************************


class FusionDataGenerator(Sequence):
    def __init__(self, base_dir, split, batch_size=32, num_classes=7, shuffle=True, **kwargs):
        super().__init__(**kwargs)
        self.base_dir = base_dir
        self.split = split
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.shuffle = shuffle

        self.mfcc_path = os.path.join(base_dir, 'mfcc', split)
        self.mel_path = os.path.join(base_dir, 'mel', split)
        self.face_path = os.path.join(base_dir, 'face_frames', split)

        self.class_names = sorted(os.listdir(self.mfcc_path))
        self.label_map = {name: idx for idx, name in enumerate(self.class_names)}
        self.sample_list = self._collect_samples()
        self.on_epoch_end()

    def _collect_samples(self):
        samples = []
        for class_name in self.class_names:
            mfcc_class_dir = os.path.join(self.mfcc_path, class_name)
            for fname in os.listdir(mfcc_class_dir):
                if fname.endswith('_mfcc.npy'):
                    base_name = fname.replace('_mfcc.npy', '')
                    samples.append((base_name, class_name))
        return samples

    def __len__(self):
        return int(np.ceil(len(self.sample_list) / self.batch_size))

    def __getitem__(self, idx):
        batch_samples = self.sample_list[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        mfcc_batch, mel_batch, face_batch, labels = [], [], [], []

        for base_name, class_name in batch_samples:
            try:
                mfcc = np.load(os.path.join(self.mfcc_path, class_name, f"{base_name}_mfcc.npy"))
                mel = np.load(os.path.join(self.mel_path, class_name, f"{base_name}_mel.npy"))
                face = np.load(os.path.join(self.face_path, class_name, f"{base_name}_face_frames.npy"))

                mfcc_batch.append(mfcc)
                mel_batch.append(mel)
                face_batch.append(face)
                labels.append(self.label_map[class_name])

            except Exception as e:
                print(f"Skipping {base_name} due to error: {e}")
                continue

        mfcc_batch = np.array(mfcc_batch)
        mel_batch = np.array(mel_batch)
        face_batch = np.array(face_batch)
        labels = to_categorical(labels, num_classes=self.num_classes)

        return (mfcc_batch, mel_batch, face_batch), labels

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.sample_list)


if __name__ == "__main__":

    train_gen = FusionDataGenerator("./dataset/processed_dataset", split="train", batch_size=32)
    val_gen = FusionDataGenerator("./dataset/processed_dataset", split="val", batch_size=32)
    test_gen = FusionDataGenerator("./dataset/processed_dataset", split="test", batch_size=32)

    # Check generator sample shapes
    x, y = train_gen[0]
    print("mfcc batch shape:", x[0].shape)  # (B, time, mfcc_dim)
    print("mel batch shape: ", x[1].shape)  # (B, time, mel_bins)
    print("face batch shape:", x[2].shape)  # (B, 3, 224,224,1)
    print("label shape:", y.shape)

    # # check model layer names
    # print([layer.name for layer in model.layers][:50])

    mfcc_shape=(x[0].shape[1], x[0].shape[2])
    mel_shape=(x[1].shape[1], x[1].shape[2])
    face_shape=(x[2].shape[1], x[2].shape[2], x[2].shape[3], x[2].shape[4])
    num_classes=7
    model, mfcc_branch = build_fusion_model(
        mfcc_shape=mfcc_shape, mel_shape=mel_shape, face_shape=face_shape, num_classes=num_classes
    )
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    model.summary()

    model.fit(x=train_gen, validation_data=val_gen, epochs=12, verbose=1)
    model.save(filepath="./models/fusion_model_trained.keras", overwrite=True)


    # ************************************ BiLSTM Attention Heatmaps *********************************

    # mfcc_branch, _ = build_bilstm_branch(mfcc_shape)
    # mfcc_branch = model.get_layer("BiLSTM_MFCC")
    attention_model = Model(inputs=mfcc_branch.input, outputs=mfcc_branch.output[1])

    # Dictionary to store per-class attention
    class_attention = {cls: [] for cls in val_gen.class_names}

    for i in range(len(val_gen)):
        (mfcc_batch, mel_batch, face_batch), labels = val_gen[i]
        class_ids = np.argmax(labels, axis=1)

        # Get attention weights (B, T)
        att_weights = attention_model.predict(mfcc_batch, verbose=0)

        for weights, cls_id in zip(att_weights, class_ids):
            cls_name = val_gen.class_names[cls_id]
            class_attention[cls_name].append(weights)

    # Average per emotion
    avg_attention_per_class = {
        cls: np.mean(np.array(v), axis=0) for cls, v in class_attention.items()
    }


    plt.figure(figsize=(12, 6))
    for cls, att_curve in avg_attention_per_class.items():
        print(cls)
        print(att_curve)
        print("\n")
        plt.plot(att_curve, label=cls)

    plt.xlabel("Time Step (MFCC Frames)")
    plt.ylabel("Average Attention Weight")
    plt.title("Bahdanau Attention Distribution per Emotion (MFCC branch)")
    plt.legend()
    plt.savefig("attention_distribution_per_emotion.png", dpi=300, bbox_inches='tight')
    # plt.show()



    neutral_curve = avg_attention_per_class["Neutral"]
    other_curves = [
        curve for cls, curve in avg_attention_per_class.items() if cls != "Neutral"
    ]
    other_avg_curve = np.mean(other_curves, axis=0)

    plt.figure(figsize=(12, 6))
    plt.plot(neutral_curve, label="Neutral", color="blue", linewidth=2)
    plt.plot(other_avg_curve, label="Other Emotions (Avg)", color="red", linewidth=2)

    plt.xlabel("Time Step (MFCC Frames)")
    plt.ylabel("Average Attention Weight")
    plt.title("Bahdanau Attention: Neutral vs Other Emotions")
    plt.legend()
    plt.savefig("attention_neutral_vs_others.png", dpi=300, bbox_inches='tight')
    # plt.show()