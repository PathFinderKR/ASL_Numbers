import cv2
import numpy as np
import os
import csv
from datetime import datetime
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 랜드마커 모델 파일 다운로드 필요 (없을 경우를 대비한 안내)
# https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

def augment_frame(frame):
    """
    데이터 증강: 밝기, 회전, 블러, 노이즈, 반전
    """
    augmentations = []
    # 1. 원본
    augmentations.append(("Original", frame))
    
    # 2. 밝게 (Brightness)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_up = cv2.add(v, 40)
    augmentations.append(("Brighter", cv2.cvtColor(cv2.merge((h, s, v_up)), cv2.COLOR_HSV2BGR)))
    
    # 3. 어둡게 (Darkness)
    v_down = cv2.subtract(v, 60)
    augmentations.append(("Darker", cv2.cvtColor(cv2.merge((h, s, v_down)), cv2.COLOR_HSV2BGR)))
    
    # 4. 회전 (Rotation)
    rows, cols = frame.shape[:2]
    M = cv2.getRotationMatrix2D((cols/2, rows/2), 10, 1)
    augmentations.append(("Rotated", cv2.warpAffine(frame, M, (cols, rows))))
    
    # 5. 블러 (Blur)
    augmentations.append(("Blur", cv2.GaussianBlur(frame, (5, 5), 0)))
    
    # 6. 노이즈 (Noise)
    noise = np.random.normal(0, 25, frame.shape).astype(np.uint8)
    noisy_frame = cv2.add(frame, noise)
    augmentations.append(("Noise", noisy_frame))
    
    # 7. 좌우 반전 (Flip)
    augmentations.append(("Flip", cv2.flip(frame, 1)))
    
    return augmentations

def recognize_asl_number(landmarks):
    """
    랜드마크(list of NormalizedLandmark)를 분석하여 ASL 숫자 1~10 판별
    """
    # Landmarks are objects with x, y, z
    # finger tips: 8, 12, 16, 20 / pips: 6, 10, 14, 18
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    
    opened = []
    for tip_idx, pip_idx in zip(tips, pips):
        if landmarks[tip_idx].y < landmarks[pip_idx].y:
            opened.append(True)
        else:
            opened.append(False)
            
    # Thumb (4, 3)
    thumb_opened = False
    if landmarks[4].x < landmarks[3].x: # Right hand assumed
        thumb_opened = True
        
    count = opened.count(True)
    
    # ASL Logic
    if count == 0 and not thumb_opened: return "10"
    if count == 1 and opened[0]: return "1"
    if count == 2 and opened[0] and opened[1]: return "2"
    if count == 3 and opened[0] and opened[1] and thumb_opened: return "3"
    if count == 4 and not thumb_opened: return "4"
    if count == 4 and thumb_opened: return "5"
    
    # Simple count fallback
    return str(count + (1 if thumb_opened else 0))

def main():
    # 모델 파일 다운로드 (실행 환경에 없을 경우 대비)
    model_path = 'hand_landmarker.task'
    if not os.path.exists(model_path):
        print("Downloading hand_landmarker model...")
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)

    # Landmarker 초기화
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)

    video_path = 'ASL_numbers.mp4'
    cap = cv2.VideoCapture(video_path)
    
    # 저장 폴더 생성 (증강된 데이터셋 확인용)
    os.makedirs('augmented_dataset', exist_ok=True)
    
    results_csv = open('recognition_results.csv', 'w', newline='', encoding='utf-8')
    csv_writer = csv.writer(results_csv)
    csv_writer.writerow(['Frame', 'Type', 'Prediction'])

    # 이전 프레임 저장 변수
    prev_gray = None
    # 변화량 임계값 (조절 가능)
    CHANGE_THRESHOLD = 300000 
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames in video: {total_frames}")

    frame_idx = 0
    saved_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # 1. 장면 변화 감지
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        is_significant = False
        
        if prev_gray is None:
            is_significant = True
        else:
            # 절대 차이 계산
            diff = cv2.absdiff(prev_gray, gray)
            non_zero_count = np.count_nonzero(diff > 25) # 픽셀 값 차이가 25 이상인 점들의 개수
            
            # 픽셀 변화량 합계 또는 개수로 판단
            # 여기서는 단순히 diff 행렬의 합을 사용하거나 변경된 픽셀 수를 사용할 수 있음
            score = np.sum(diff)
            if score > CHANGE_THRESHOLD:
                is_significant = True
        
        prev_gray = gray
        
        # 유의미한 프레임이거나, 너무 오랫동안 저장이 안 되었다면 강제 저장 (예: 30프레임마다)
        if is_significant or (frame_idx % 30 == 0): 
            saved_count += 1
            aug_frames = augment_frame(frame)
            
            for label, aug_img in aug_frames:
                # MediaPipe Image 객체로 변환
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(aug_img, cv2.COLOR_BGR2RGB))
                
                # 감지
                detection_result = detector.detect(mp_image)
                
                prediction = "None"
                if detection_result.hand_landmarks:
                    prediction = recognize_asl_number(detection_result.hand_landmarks[0])
                
                csv_writer.writerow([frame_idx, label, prediction])
                
                # 데이터셋 확보 (모든 유의미한 프레임 저장)
                # 파일명: f{프레임번호}_{증강타입}_pred{예측값}.jpg
                safe_pred = prediction if prediction != "None" else "Unknown"
                cv2.imwrite(f'augmented_dataset/f{frame_idx}_{label}_pred{safe_pred}.jpg', aug_img)
                    
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"Processing frame {frame_idx}/{total_frames} (Saved {saved_count} significant frames)...")

    cap.release()
    results_csv.close()
    print(f"Process complete. Extracted and processed {saved_count} significant frames out of {total_frames}.")

if __name__ == "__main__":
    main()
