import os
import sys
from pathlib import Path
from tqdm import tqdm
from time import sleep
import numpy as np
import librosa
import cv2
from moviepy import VideoFileClip
from pathlib import Path
from mtcnn.mtcnn import MTCNN
from tensorflow.keras.utils import Sequence, to_categorical

# Settings
VIDEO_EXT = [".mp4", ".avi", ".mov", ".flv"]
N_FRAMES = 3
HOP_LENGTH = 256  # samples between frames
FRAME_SIZE = (224, 224)
desired_duration = 5  # seconds
AUDIO_SR = 16000
target_length = desired_duration * AUDIO_SR
MFCC_N = 40
MEL_N = 64

# ************************** Pre-Process ***************************************************

def crop_face(image):
    detector = MTCNN(stages="face_detection_only", device="CPU:0")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    img_W = int(image.shape[1])
    img_H = int(image.shape[0])

    detected_faces = detector.detect_faces(image=image)

    if not detected_faces:
        return None  # No face detected

    x1, y1, w, h = detected_faces[0]['box']
    x2, y2 = x1 + w, y1 + h

    # Crop the image
    face_crop = image[y1:y2, x1:x2]
    return face_crop




def extract_mfcc(y, sr):
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=MFCC_N, hop_length=HOP_LENGTH).T


def extract_mel(y, sr):
    return librosa.feature.melspectrogram(y=y, sr=sr, n_mels=MEL_N, hop_length=HOP_LENGTH).T


def extract_face_frames(video_path, frame_size=(224, 224), timestamps=[0.1, 0.5, 0.9]):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise Exception(f"Failed to open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = total_frames / fps

    frames = []
    for t in timestamps:
        sec = t * duration
        frame_idx = int(sec * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            print(f"Could not read frame at {sec:.2f}s from {video_path}")
            continue
        crop_frame = crop_face(frame)
        gray = cv2.cvtColor(crop_frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, frame_size)
        frames.append(resized[..., np.newaxis])  # Add channel dim

    cap.release()

    if len(frames) != len(timestamps):
        # Pad with zeros if some frames were missing
        print(f"Warning: {len(frames)} out of {len(timestamps)} frames extracted for {video_path}")
        while len(frames) < len(timestamps):
            frames.append(np.zeros((frame_size[1], frame_size[0], 1), dtype=np.uint8))

    return np.stack(frames)  # Shape: (3, 224, 224, 1)



def save_features(output_dir, subdir, split, label, name, data):
    out_path = os.path.join(output_dir, subdir, split, label)
    os.makedirs(out_path, exist_ok=True)
    file_path = os.path.join(out_path, f"{name}_{subdir}.npy")
    np.save(file_path, data)



def process_video_file(video_path, output_root, split):
    label = video_path.parent.name
    name = video_path.stem
    # Extract audio
    try:
        clip = VideoFileClip(str(video_path))
        audio = clip.audio
        audio_path = f"temp/{name}_temp.wav"
        audio.write_audiofile(audio_path, logger=None)
        y, sr = librosa.load(audio_path, sr=AUDIO_SR)

        if len(y) < target_length:
            # Pad with zeros if shorter
            y = np.pad(y, (0, target_length - len(y)), mode='constant')
        elif len(y) > target_length:
            # Trim if longer
            y = y[:target_length]

        # MFCC & MEL
        mfcc_feat = extract_mfcc(y, sr)
        mel_feat = extract_mel(y, sr)

        # Face frames
        face_feat = extract_face_frames(video_path)

        # Save
        save_features(output_dir=output_root, subdir=f"mfcc", split=split, label=label, name=name, data=mfcc_feat)
        save_features(output_dir=output_root, subdir=f"mel", split=split, label=label, name=name, data=mel_feat)
        save_features(output_dir=output_root, subdir=f"face_frames", split=split, label=label, name=name, data=face_feat)

        os.remove(audio_path)
        # print(f"Processed {name}", end='')
    except Exception as e:
        print(f"Error processing {video_path}: {e}")


def show_progress(current, total, bar_length=30, text=''):
    percent = (current / total) * 100
    filled_length = int(bar_length * current // total)
    bar = '|' * filled_length + '-' * (bar_length - filled_length)
    print(f'\r{current} / {total}   {percent:.0f}%  [{text}]', end='')


def process_dataset(data_dir, output_dir, slpit_dir, emotion_dir):
    directory = Path(data_dir)
    file_count = sum(1 for file in directory.rglob('*') if file.is_file() and any(item in file.suffix.lower() for item in VIDEO_EXT) and len(str(file).split('\\')) >= 5 and str(file).split('\\')[2] == slpit_dir and str(file).split('\\')[3] == emotion_dir)
    current = 1
    progress_stepp = 100/file_count

    for file in directory.rglob('*'):
        if file.is_file() and any(item in file.suffix.lower() for item in VIDEO_EXT) and len(str(file).split('\\')) >= 5:
            split = str(file).split('\\')[2]
            emotion = str(file).split('\\')[3]
            if split == slpit_dir and emotion == emotion_dir:
                process_video_file(file, Path(output_dir), split)
                show_progress(current=current, total=file_count, text=f'Processed {file}')
                current += 1

def main():
    if len(sys.argv) != 3:
        print("Usage: python pre_process.py split emotion")
        return

    split_arg = sys.argv[1]
    emotion_arg = sys.argv[2]
    process_dataset(data_dir="./dataset/split_dataset", output_dir="./dataset/processed_dataset", slpit_dir=split_arg, emotion_dir=emotion_arg)

if __name__ == "__main__":
    main()

