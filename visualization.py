import os
import numpy as np
import librosa
import cv2
from moviepy import VideoFileClip
from pathlib import Path
from mtcnn.mtcnn import MTCNN
import tensorflow as tf
from keras.utils import Sequence, to_categorical
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from keras.models import Model
from keras.applications import ResNet50
from keras.layers import Layer, Input, TimeDistributed, GlobalAveragePooling1D, Average, Bidirectional, LSTM, Dropout, Flatten, Attention, Conv1D, MaxPooling1D, MaxPooling2D, BatchNormalization, Conv2D, GlobalAveragePooling2D, Concatenate, Dense
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from keras.models import load_model

from train_model import BahdanauAttention, FusionDataGenerator





model = load_model("./models/fusion_model_trained.h5",
                   custom_objects={"BahdanauAttention": BahdanauAttention,})

train_gen = FusionDataGenerator("./dataset/processed_dataset", split="train", batch_size=32)
val_gen = FusionDataGenerator("./dataset/processed_dataset", split="test", batch_size=32)


# ************************************ BiLSTM Attention Heatmaps *********************************

# # Extract the BahdanauAttention layer
# attention_layer = model.get_layer("bahdanau_attention")

# # Build a model that takes MFCC input and outputs attention weights
# attention_model = tf.keras.Model(
#     inputs=model.input[0],             # MFCC branch input
#     outputs=attention_layer.output[1]  # [1] is attention weights
# )

# # Dictionary to store per-class attention
# class_attention = {cls: [] for cls in val_gen.class_names}

# # Loop over validation set
# for i in range(len(val_gen)):
#     (mfcc_batch, mel_batch, face_batch), labels = val_gen[i]
#     class_ids = np.argmax(labels, axis=1)

#     # Get attention weights for this batch
#     att_weights = attention_model.predict(mfcc_batch, verbose=0)  # shape (B, T)

#     for weights, cls_id in zip(att_weights, class_ids):
#         cls_name = val_gen.class_names[cls_id]
#         class_attention[cls_name].append(weights)

# # Average attention per emotion
# avg_attention_per_class = {
#     cls: np.mean(np.array(v), axis=0) for cls, v in class_attention.items()
# }

# # -------- Plot 1: Per-emotion attention curves --------
# plt.figure(figsize=(12, 6))
# for cls, att_curve in avg_attention_per_class.items():
#     plt.plot(att_curve, label=cls)

# plt.xlabel("Time Step (MFCC Frames)")
# plt.ylabel("Average Attention Weight")
# plt.title("Bahdanau Attention Distribution per Emotion (MFCC branch)")
# plt.legend()
# plt.savefig("attention_distribution_per_emotion.png", dpi=300, bbox_inches='tight')
# plt.show()

# # -------- Plot 2: Neutral vs Others --------
# neutral_curve = avg_attention_per_class["Neutral"]
# other_curves = [
#     curve for cls, curve in avg_attention_per_class.items() if cls != "Neutral"
# ]
# other_avg_curve = np.mean(other_curves, axis=0)

# plt.figure(figsize=(12, 6))
# plt.plot(neutral_curve, label="Neutral", color="blue", linewidth=2)
# plt.plot(other_avg_curve, label="Other Emotions (Avg)", color="red", linewidth=2, linestyle="--")

# plt.xlabel("Time Step (MFCC Frames)")
# plt.ylabel("Average Attention Weight")
# plt.title("Bahdanau Attention: Neutral vs Other Emotions")
# plt.legend()
# plt.savefig("attention_neutral_vs_others.png", dpi=300, bbox_inches='tight')
# plt.show()



# ************************************ Model Visualization (t-SNE) *********************************


# Step 1: Create an embedding model (up to the layer before softmax)
embedding_model = Model(inputs=model.input, outputs=model.get_layer(index=-2).output)  # index -2 = last Dense before softmax

# Step 2: Collect embeddings and labels from the validation generator
all_embeddings = []
all_labels = []

for i in range(len(val_gen)):
    inputs, labels = val_gen[i]
    embeddings = embedding_model.predict(inputs, verbose=0)
    all_embeddings.append(embeddings)
    all_labels.extend(np.argmax(labels, axis=1))

all_embeddings = np.vstack(all_embeddings)
all_labels = np.array(all_labels)

pca = PCA(n_components=50)
reduced = pca.fit_transform(all_embeddings)

# Step 3: Apply t-SNE
tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=50,          # Increase: encourages larger cluster separation
    n_iter_without_progress=2000,            # More optimization steps for better separation
    learning_rate=150,      # Higher: can help spread points apart
    early_exaggeration=20,  # Higher exaggeration = more cluster separation in early stage
)
tsne_result = tsne.fit_transform(all_embeddings)
print(tsne_result)

# Step 4: Plot t-SNE results
label_names = val_gen.class_names
plt.figure(figsize=(10, 7))
for i, class_name in enumerate(label_names):
    idx = all_labels == i
    plt.scatter(tsne_result[idx, 0], tsne_result[idx, 1], label=class_name, alpha=0.6)

plt.legend()
plt.title("t-SNE Visualization of Learned Embeddings (Validation Set)")
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")
plt.grid(True)
plt.tight_layout()
plt.savefig("Embeddings.png", dpi=300, bbox_inches='tight')
# plt.show()