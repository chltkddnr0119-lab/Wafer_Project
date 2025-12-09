import pandas as pd
import numpy as np
import requests
import time
import random
import os
import sys
import glob

# -------------------------
# 설정
# -------------------------
SERVER_URL = "http://127.0.0.1:5000/predict"

# -------------------------
# 파일 찾기 함수
# -------------------------
def find_lswmd_pkl():
    if os.path.exists("LSWMD.pkl"): return "LSWMD.pkl"
    home = os.path.expanduser("~")
    search_paths = [
        os.path.join(home, "OneDrive", "바탕 화면", "새 폴더", "LSWMD.pkl"),
        os.path.join(home, "Desktop", "LSWMD.pkl"),
        os.path.join(home, "Downloads", "LSWMD.pkl")
    ]
    for p in search_paths:
        if os.path.exists(p): return p
    return None

# -------------------------
# 라벨 정리 함수
# -------------------------
def get_clean_label(raw_label):
    if isinstance(raw_label, (list, np.ndarray)):
        if len(raw_label) == 0: return 'none'
        try: return str(raw_label[0][0])
        except: return str(raw_label)
    return str(raw_label)

# -------------------------
# 데이터 로드 및 분리 (핵심!)
# -------------------------
print("=========================================")
pkl_path = find_lswmd_pkl()

if pkl_path is None:
    print("❌ 오류: 'LSWMD.pkl' 파일을 찾을 수 없습니다.")
    sys.exit()

print(f"📂 데이터 로딩 중... ({pkl_path})")
try:
    df = pd.read_pickle(pkl_path)
except Exception as e:
    print(f"❌ 파일 읽기 실패: {e}")
    sys.exit()

# 전처리
df['dim'] = df.waferMap.apply(lambda x: (np.size(x, 0), np.size(x, 1)))
sub_df = df.loc[df['dim'] == (26, 26)].reset_index(drop=True)
sub_df['failureType'] = sub_df['failureType'].apply(get_clean_label)

# [중요] 불량과 정상을 따로 저장
defect_df = sub_df[sub_df['failureType'] != 'none'].reset_index(drop=True)
normal_df = sub_df[sub_df['failureType'] == 'none'].reset_index(drop=True)

print(f"✅ 데이터 준비 완료!")
print(f"   - 불량 데이터: {len(defect_df)}개")
print(f"   - 정상 데이터: {len(normal_df)}개")
print("=========================================")

# -------------------------
# 전송 함수 (수정됨)
# -------------------------
def send_random_wafer():
    # 50% 확률로 불량 데이터를 선택 (원래는 불량이 5%도 안 됨)
    if random.random() < 0.5:
        target_df = defect_df
        msg = "🔥 [강제 불량]"
    else:
        target_df = normal_df
        msg = "🟢 [일반 정상]"

    # 선택된 그룹에서 랜덤 추출
    idx = random.randint(0, len(target_df)-1)
    wafer = target_df.iloc[idx]['waferMap']
    real_label = target_df.iloc[idx]['failureType']
    
    payload = {'wafer_map': wafer.tolist()}
    
    try:
        start_time = time.time()
        response = requests.post(SERVER_URL, json=payload)
        latency = (time.time() - start_time) * 1000 
        
        if response.status_code == 200:
            res_json = response.json()
            pred_label = res_json.get('result', 'Unknown')
            
            # 결과 출력
            if real_label == pred_label:
                print(f"{msg} 정답! (실제: {real_label:<10} == 예측: {pred_label:<10})")
            else:
                print(f"{msg} 오답.. (실제: {real_label:<10} != 예측: {pred_label:<10})")
                
        else:
            print(f"⚠️ 서버 오류: {response.status_code}")
            
    except:
        print("❌ 연결 실패: 서버(app.py)를 켜주세요.")

# -------------------------
# 실행 루프
# -------------------------
while True:
    print("\n[대기] Enter: 1회 전송 / a: 자동 모드 / q: 종료")
    mode = input(">> ").strip().lower()
    
    if mode == 'q': break
    elif mode == 'a':
        print("🚀 자동 전송 시작 (멈추려면 Ctrl+C)...")
        try:
            while True:
                send_random_wafer()
                time.sleep(1.5) # 1.5초마다 전송
        except KeyboardInterrupt:
            print("\n⏹️ 중지됨")
    else:
        send_random_wafer()