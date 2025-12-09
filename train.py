import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Input, models
from sklearn.model_selection import train_test_split

# 환경 설정
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)

# -------------------------
# 1. 데이터 로드 (고속 처리)
# -------------------------
print("📂 데이터 로딩 중...")
if os.path.exists("LSWMD.pkl"):
    df = pd.read_pickle("LSWMD.pkl")
else:
    print("❌ LSWMD.pkl 파일이 없습니다! 파일을 프로젝트 폴더에 넣어주세요.")
    exit()

print("⚡ 전처리 및 데이터 변환 중 (고속 모드)...")
df['waferMapDim'] = df.waferMap.apply(lambda x: (np.size(x, 0), np.size(x, 1)))
sub_df = df.loc[df['waferMapDim'] == (26, 26)].reset_index(drop=True)

def get_label(val):
    try: return val[0][0]
    except: return 'none'

sub_df['failureType'] = sub_df['failureType'].apply(get_label)
mapping_type = {'Center':0, 'Donut':1, 'Edge-Loc':2, 'Edge-Ring':3, 'Loc':4, 'Random':5, 'Scratch':6, 'Near-full':7, 'none':8}
valid_idx = sub_df['failureType'].isin(mapping_type.keys())
filtered_df = sub_df[valid_idx]

# 리스트 변환 (속도 핵심)
x = np.array(filtered_df['waferMap'].tolist())
y = np.array(filtered_df['failureType'].tolist())
x = x.reshape((-1, 26, 26, 1))

# 원-핫 인코딩
new_x = np.zeros((len(x), 26, 26, 3), dtype=np.float32)
for c in (0, 1, 2):
    new_x[..., c] = (x[..., 0].astype(int) == c).astype(np.float32)

print(f"✅ 데이터 준비 완료: {new_x.shape}")

# -------------------------
# 2. 데이터 증강 (Autoencoder)
# -------------------------
input_shape = (26, 26, 3)
input_tensor = Input(input_shape)
x_ae = layers.Conv2D(32, (3,3), padding='same', activation='relu')(input_tensor)
x_ae = layers.MaxPool2D()(x_ae)
x_ae = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x_ae)
encoded = layers.MaxPool2D()(x_ae)

x_ae = layers.Conv2DTranspose(64, (3,3), padding='same', activation='relu')(encoded)
x_ae = layers.UpSampling2D()(x_ae)
x_ae = layers.Conv2DTranspose(32, (3,3), padding='same', activation='relu')(x_ae)
x_ae = layers.UpSampling2D()(x_ae)
x_ae = layers.Conv2DTranspose(3, (3,3), padding='same', activation='sigmoid')(x_ae)
decoded = layers.Resizing(26, 26)(x_ae) 

ae = models.Model(input_tensor, decoded)
ae.compile(optimizer='Adam', loss='mse')

print("🤖 AE 학습 및 데이터 증강 시작 (잠시만 기다려주세요)...")
ae.fit(new_x, new_x, batch_size=1024, epochs=5, verbose=0)

# 증강 로직
aug_x_list, aug_y_list = [], []
for f in np.unique(y):
    if f == 'none': continue
    target_idx = np.where(y == f)[0]
    target_x = new_x[target_idx]
    gen_count = 2000 // len(target_x)
    if gen_count < 1: gen_count = 1
    
    pred_x = ae.predict(target_x, verbose=0)
    for _ in range(gen_count):
        noise = np.random.normal(0, 0.05, pred_x.shape)
        aug_data = np.clip(pred_x + noise, 0, 1)
        aug_x_list.append(aug_data)
        aug_y_list.extend([f] * len(target_x))

if aug_x_list:
    new_x = np.concatenate([new_x, np.concatenate(aug_x_list, axis=0)], axis=0)
    y = np.concatenate([y, np.array(aug_y_list)], axis=0)

# -------------------------
# 3. CNN 모델 학습
# -------------------------
label_to_id = {name: i for i, name in enumerate(np.unique(y))}
id_to_label = {i: name for name, i in label_to_id.items()}
y_ids = np.array([label_to_id[label] for label in y])

x_train, x_test, y_train, y_test = train_test_split(new_x, y_ids, test_size=0.2, stratify=y_ids)

input_cnn = Input(shape=(26, 26, 3))
c = layers.Conv2D(32, (3,3), padding='same', activation='relu')(input_cnn)
c = layers.MaxPool2D()(c)
c = layers.Conv2D(64, (3,3), padding='same', activation='relu')(c)
c = layers.MaxPool2D()(c)
c = layers.Conv2D(128, (3,3), padding='same', activation='relu')(c)
c = layers.MaxPool2D()(c)
c = layers.Flatten()(c)
c = layers.Dense(512, activation='relu')(c)
c = layers.Dropout(0.5)(c)
output_cnn = layers.Dense(len(label_to_id), activation='softmax')(c)

model = models.Model(input_cnn, output_cnn)
model.compile(optimizer='Adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("🔥 CNN 모델 학습 시작...")
hist = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=15, batch_size=256)

# -------------------------
# 4. 결과 저장
# -------------------------
model.save("wafer_model.h5")
with open("label_mapping.json", "w") as f:
    json.dump(id_to_label, f)

# 요약 정보 저장 (웹 대시보드용)
summary = {
    "test_acc": float(model.evaluate(x_test, y_test, verbose=0)[1]),
    "class_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
}
with open("training_summary.json", "w") as f:
    json.dump(summary, f)

# 그래프 저장 (static 폴더)
plt.figure()
plt.plot(hist.history['accuracy'], label='train')
plt.plot(hist.history['val_accuracy'], label='val')
plt.title('Model Accuracy')
plt.legend()
plt.savefig(os.path.join(STATIC_DIR, '5_accuracy_plot.png'))

print("✅ 학습 완료! 'wafer_model.h5' 및 설정 파일들이 생성되었습니다.")