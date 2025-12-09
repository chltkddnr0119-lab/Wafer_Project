import os
import matplotlib
matplotlib.use('Agg')

from flask import Flask, request, jsonify, render_template, make_response
import numpy as np
import json
import sqlite3
import io
import csv
import tensorflow as tf
from datetime import datetime

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)

# -------------------------
# 설정 및 모델 로드
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = "wafer_model.h5"
LABEL_PATH = "label_mapping.json"
DB_PATH = "wafer_logs.db"

# 모델 로드
print("⏳ 모델 및 설정 로딩 중...")
if os.path.exists(MODEL_PATH) and os.path.exists(LABEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(LABEL_PATH, "r") as f:
            id_to_label = {int(k): v for k, v in json.load(f).items()}
        print("✅ 모델 로드 성공!")
    except Exception as e:
        print(f"❌ 모델 로딩 에러: {e}")
        model = None
else:
    model = None
    print("⚠️ 모델 파일이 없습니다. g.py를 먼저 실행하세요.")

# DB 초기화 (구조 변경됨: wafer_map 추가)
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            pred_label TEXT,
            confidence REAL,
            wafer_map TEXT 
        )
    """)
    conn.commit()
    conn.close()

init_db()

# -------------------------
# 기능 함수
# -------------------------
def preprocess_input(wafer_list):
    data = np.array(wafer_list)
    new_x = np.zeros((26, 26, 3), dtype=np.float32)
    for c in (0, 1, 2):
        new_x[..., c] = (data.astype(int) == c).astype(np.float32)
    return np.expand_dims(new_x, axis=0)

# [수정됨] 웨이퍼 맵도 같이 저장
def save_log(label, conf, wafer_map):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    # 리스트를 JSON 문자열로 변환하여 저장
    map_str = json.dumps(wafer_map)
    cur.execute("INSERT INTO predictions (created_at, pred_label, confidence, wafer_map) VALUES (?, ?, ?, ?)",
                (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), label, conf, map_str))
    conn.commit()
    conn.close()

# -------------------------
# 라우팅 & API
# -------------------------
@app.route('/')
def index():
    summary_path = "training_summary.json"
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    return render_template('index.html', summary=summary)

@app.route('/logs')
def logs_page():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 200")
    logs = cur.fetchall()
    conn.close()
    return render_template('logs.html', logs=logs)

@app.route('/predict_demo')
def predict_demo_page():
    return render_template('predict_demo.html')

# 1. 대시보드 상태
@app.route('/api/status')
def api_status():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    # 최근 로그
    cur.execute("SELECT id, created_at, pred_label, confidence FROM predictions ORDER BY id DESC LIMIT 5")
    logs = cur.fetchall()
    
    # 통계
    cur.execute("SELECT pred_label, COUNT(*) FROM predictions GROUP BY pred_label")
    stats = {label: count for label, count in cur.fetchall()}
    
    # 추이 그래프
    cur.execute("""
        SELECT substr(created_at, 12, 5) as tm, COUNT(*) 
        FROM predictions 
        WHERE pred_label != 'none'
        GROUP BY tm 
        ORDER BY tm DESC 
        LIMIT 10
    """)
    trend_raw = cur.fetchall()
    conn.close()

    trend_raw.sort(key=lambda x: x[0]) 
    return jsonify({
        "logs": logs,
        "stats": stats,
        "total": sum(stats.values()),
        "trend_labels": [x[0] for x in trend_raw],
        "trend_data": [x[1] for x in trend_raw]
    })

# 2. [NEW] 히트맵 데이터 API
@app.route('/api/heatmap')
def api_heatmap():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    # 불량(none 제외)인 웨이퍼 맵만 전부 가져오기
    cur.execute("SELECT wafer_map FROM predictions WHERE pred_label != 'none'")
    rows = cur.fetchall()
    conn.close()

    # 26x26 빈 맵 생성
    heatmap = np.zeros((26, 26), dtype=int)

    if rows:
        for row in rows:
            try:
                # 저장된 JSON 문자열을 리스트로 복원
                wm = np.array(json.loads(row[0]))
                # 2(불량)인 위치만 1씩 더하기
                heatmap += (wm == 2).astype(int)
            except:
                continue

    return jsonify({"heatmap": heatmap.tolist(), "max_val": int(np.max(heatmap)) if rows else 1})

# 3. CSV 다운로드
@app.route('/download_csv')
def download_csv():
    filename = request.args.get('filename', 'wafer_logs')
    if not filename.endswith('.csv'): filename += '.csv'

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT created_at, pred_label, confidence FROM predictions ORDER BY id DESC")
    rows = cur.fetchall()
    conn.close()

    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(['Time', 'Result', 'Confidence'])
    cw.writerows(rows)
    output = make_response(si.getvalue())
    output.headers["Content-Disposition"] = f"attachment; filename={filename}"
    output.headers["Content-type"] = "text/csv"
    return output

# 4. 예측 API (수정됨: 맵 저장)
@app.route('/predict', methods=['POST'])
def predict():
    if model is None: return jsonify({"error": "Model not loaded"}), 500
    try:
        data = request.get_json()
        wafer_map = data['wafer_map']
        
        input_tensor = preprocess_input(wafer_map)
        pred = model.predict(input_tensor, verbose=0)
        label = id_to_label[np.argmax(pred)]
        conf = float(np.max(pred)) * 100
        
        save_log(label, conf, wafer_map) # 맵 데이터도 같이 저장
        
        print(f"📢 [Client] 예측: {label} ({conf:.1f}%)")
        return jsonify({"result": label, "confidence": conf})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# 5. 그리기 테스트 API
@app.route('/api/predict_test', methods=['POST'])
def predict_test():
    if model is None: return jsonify({"error": "Model not loaded"}), 500
    try:
        data = request.get_json()
        input_tensor = preprocess_input(data['wafer_map'])
        pred = model.predict(input_tensor, verbose=0)
        label = id_to_label[np.argmax(pred)]
        conf = float(np.max(pred)) * 100
        return jsonify({"result": label, "confidence": conf})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)