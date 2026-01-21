import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import csv
import os

# 설정
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "asl_resnet_model.pth"
VIDEO_PATH = "ASL_numbers.mp4"

# 모델 로드 함수
def load_model():
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model

def main():
    if not os.path.exists(MODEL_PATH):
        print("Model file not found!")
        return

    model = load_model()
    
    # 전처리 (학습 시와 동일하게)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 결과 저장용
    csv_file = open('final_predictions.csv', 'w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['Frame', 'Predicted_Number'])
    
    txt_file = open('final_predictions.txt', 'w', encoding='utf-8')
    txt_file.write("ASL Numbers Recognition Results\n")
    txt_file.write("================================\n")

    frame_idx = 0
    print(f"Starting inference on {total_frames} frames...")

    with torch.no_grad():
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # OpenCV (BGR) -> PIL (RGB)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            
            # 전처리 및 배치 차원 추가
            input_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
            
            # 추론
            outputs = model(input_tensor)
            _, predicted = torch.max(outputs, 1)
            
            # 0~9 -> 1~10 변환
            result_number = predicted.item() + 1
            
            # 결과 저장
            csv_writer.writerow([frame_idx, result_number])
            
            # 일정 간격으로 텍스트 파일 및 콘솔 기록
            if frame_idx % 30 == 0:
                msg = f"Frame {frame_idx}: Recognized Number {result_number}"
                txt_file.write(msg + "\n")
                if frame_idx % 300 == 0:
                    print(msg)
            
            frame_idx += 1

    cap.release()
    csv_file.close()
    txt_file.close()
    print(f"\nInference complete! Results saved to 'final_predictions.csv' and 'final_predictions.txt'.")

if __name__ == "__main__":
    main()
