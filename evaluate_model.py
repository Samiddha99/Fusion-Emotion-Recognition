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
from keras.models import Model, load_model
from keras.applications import ResNet50
from keras.layers import Layer, Input, TimeDistributed, GlobalAveragePooling1D, Average, Bidirectional, LSTM, Dropout, Flatten, Attention, Conv1D, MaxPooling1D, MaxPooling2D, BatchNormalization, Conv2D, GlobalAveragePooling2D, Concatenate, Dense
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

from train_model import BahdanauAttention, FusionDataGenerator




if __name__ == "__main__":
    model = load_model(filepath="./models/fusion_model_trained.keras", custom_objects={"BahdanauAttention": BahdanauAttention,})
    
    train_gen = FusionDataGenerator("./dataset/processed_dataset", split="train", batch_size=32, workers=3, use_multiprocessing=True)
    val_gen = FusionDataGenerator("./dataset/processed_dataset", split="val", batch_size=32, workers=3, use_multiprocessing=True)
    test_gen = FusionDataGenerator("./dataset/processed_dataset", split="test", batch_size=32, workers=3, use_multiprocessing=True)


    # ************************************ Model Visualization (t-SNE) *********************************


    # Step 1: Create an embedding model (up to the layer before softmax)
    embedding_model = Model(inputs=model.input, outputs=model.get_layer(index=-2).output)  # index -2 = last Dense before softmax

    # Step 2: Collect embeddings and labels from the validation generator
    all_embeddings = []
    all_labels = []

    for i in range(len(test_gen)):
        inputs, labels = test_gen[i]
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
        max_iter=2000,            # More optimization steps for better separation
        learning_rate=150,      # Higher: can help spread points apart
        early_exaggeration=20,  # Higher exaggeration = more cluster separation in early stage
    )
    tsne_result = tsne.fit_transform(all_embeddings)
    np.savetxt("tsne_result.csv", tsne_result, delimiter=",")

    # Step 4: Plot t-SNE results
    label_names = test_gen.class_names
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


    # ************************************ Classification Report *********************************
 
    y_pred_probs = model.predict(x=test_gen, verbose=1)
    # print("Pred shape:", y_pred_probs.shape)

    # 2. Convert predicted probabilities to class labels
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 3. True labels from generator
    # y_true = test_gen.classes
    y_true_list = []
    for i in range(len(test_gen)):
        _, labels = test_gen[i]   # __getitem__ returns (X_batch, y_batch)
        y_true_list.append(labels)
    y_true = np.concatenate(y_true_list, axis=0)
    y_true = np.argmax(y_true, axis=1)

    # 4. Class labels
    class_labels = list(test_gen.class_names)

    # 5. Classification report
    print(classification_report(y_true, y_pred, target_names=class_labels))

    # 6. Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # 7. Save confusion matrix as an image
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_labels,
                yticklabels=class_labels)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    # plt.close()