import torch
import torch.nn as nn
from torchvision import models
import coremltools as ct
import os

# 설정
MODEL_PATH = "asl_resnet_model.pth"
COREML_PATH = "ASL_ResNet18.mlpackage"
LABELS = [str(i) for i in range(1, 11)] # "1" ~ "10"

def load_pytorch_model():
    print("Loading PyTorch model...")
    # 모델 구조 정의 (ResNet18 + FC layer 수정)
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10)
    
    # 가중치 로드 (CPU로 로드)
    device = torch.device('cpu')
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found.")
        return

    # 1. PyTorch 모델 준비
    model = load_pytorch_model()

    # 2. TorchScript로 트레이싱 (Tracing)
    print("Tracing model with JIT...")
    # 더미 입력 데이터 (Batch Size 1, RGB 3채널, 224x224)
    dummy_input = torch.rand(1, 3, 224, 224)
    traced_model = torch.jit.trace(model, dummy_input)

    # 3. Core ML로 변환
    print("Converting to Core ML...")
    
    # 이미지 전처리(Normalization) 정보를 모델에 포함시키려면 ImageType을 사용해야 하지만,
    # 가장 범용적인 사용(Swift에서 전처리 제어)을 위해 TensorType을 사용합니다.
    # 입력 이름: "input" / 출력 이름: "output"
    
    model_coreml = ct.convert(
        traced_model,
        inputs=[ct.TensorType(name="input_image", shape=dummy_input.shape)],
        outputs=[ct.TensorType(name="class_probabilities")],
        classifier_config=ct.ClassifierConfig(LABELS), # 분류기로 설정 (Top-1 라벨 자동 매핑 가능)
        convert_to="mlprogram" # 최신 포맷 (.mlpackage)
    )

    # 4. 메타데이터 추가
    model_coreml.author = "Gemini CLI Agent"
    model_coreml.license = "MIT"
    model_coreml.short_description = "ASL Number Recognition (1-10) based on ResNet18"
    model_coreml.version = "1.0"
    model_coreml.user_defined_metadata["com.apple.coreml.model.preview.type"] = "imageClassifier"

    # 5. 저장
    model_coreml.save(COREML_PATH)
    print(f"Success! Model saved to: {os.path.abspath(COREML_PATH)}")
    print("\n[Usage Note]")
    print("Copy this .mlpackage folder to your Mac.")
    print("In Xcode, drag and drop it into your project.")
    print("The input expects a normalized Tensor (1, 3, 224, 224).")

if __name__ == "__main__":
    main()
