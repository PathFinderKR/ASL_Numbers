import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
import re

# 설정
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = 'augmented_dataset'

# 데이터셋 클래스 정의
class ASLDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.files = []
        self.labels = []
        
        # 파일 목록 스캔 및 라벨 파싱
        # 파일명 예: f100_Original_pred1.jpg
        all_files = os.listdir(img_dir)
        pattern = re.compile(r'pred(\d+)')
        
        for f in all_files:
            if not f.endswith('.jpg'): continue
            if "predUnknown" in f: continue # Unknown은 제외
            
            match = pattern.search(f)
            if match:
                label_str = match.group(1)
                label = int(label_str)
                
                # 라벨 1~10을 0~9로 매핑 (PyTorch는 0부터 시작하는 클래스 인덱스 필요)
                if 1 <= label <= 10:
                    self.files.append(f)
                    self.labels.append(label - 1)
        
        print(f"Loaded {len(self.files)} images from {img_dir}. Excluded Unknowns.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_name = self.files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # 에러 시 임의의 검은 이미지 반환 (학습 중단 방지)
            image = Image.new('RGB', (224, 224))
            
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def main():
    print(f"Using device: {DEVICE}")
    
    # 전처리 정의
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # 데이터셋 준비
    dataset = ASLDataset(DATA_DIR, transform=transform)
    
    # Train/Val 분리 (8:2)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 모델 정의 (ResNet18)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # 마지막 레이어 수정 (10개 클래스)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 10) # 0~9 (mapped from 1~10)
    
    model = model.to(DEVICE)
    
    # 손실함수 및 최적화
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 학습 루프
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        # 검증
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss/len(train_loader):.4f}, Val Acc: {val_acc:.2f}%")
        
    # 모델 저장
    torch.save(model.state_dict(), "asl_resnet_model.pth")
    print("Training complete. Model saved to 'asl_resnet_model.pth'.")

if __name__ == "__main__":
    main()
