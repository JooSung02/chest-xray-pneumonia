# 흉부 X-ray 폐렴 분류 (ResNet18 전이학습)

흉부 X-ray 이미지로 정상(NORMAL) / 폐렴(PNEUMONIA) 이진 분류

수업에서 이론으로만 배운 CNN을 직접 다뤄 보려고 시작한 학습용 프로젝트. AI의 도움을 받아 단계별로 공부하면서 진행함.

- 데이터셋: [Kaggle - Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- 환경: Google Colab (T4 GPU)
- 사용 기술: Python, PyTorch, torchvision, scikit-learn

## 데이터

| split | NORMAL | PNEUMONIA |
| --- | --- | --- |
| train | 1,341 | 3,875 |
| val | 8 | 8 |
| test | 234 | 390 |

문제점
1. train 클래스 불균형 (약 1:2.9)
2. val 세트가 16장뿐이라 검증용으로 쓰기 어려움

## 진행 과정

1. train에서 15%를 클래스별로 떼어 새 val로 사용 (stratified split, train 4,432 / val 784)
2. ImageFolder 대신 커스텀 Dataset 작성, 흑백 X-ray를 RGB 3채널로 변환
3. 증강: Resize(224), RandomHorizontalFlip, RandomRotation(10)
4. class weight (NORMAL 1.95 / PNEUMONIA 0.67)를 CrossEntropyLoss에 적용
5. ImageNet 사전학습 ResNet18 출력층을 2클래스로 교체해서 전이학습
6. Adam (lr 1e-4), ReduceLROnPlateau, 10 epoch, val F1 기준 best 모델 저장
7. test 세트(624장)로 최종 평가, Grad-CAM 시각화

## 결과 (test 624장)

| Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| 0.824 | 0.783 | 0.992 | 0.543 | 0.876 | 0.926 |

![training curves](images/training_curves.png)

![confusion matrix](images/confusion_matrix.png)

- 폐렴 390건 중 387건 검출 (FN 3)
- 대신 정상 234건 중 107건을 폐렴으로 오진 (FP 107)
- val F1은 0.988인데 test는 0.876 → train/val과 test의 분포 차이로 보임

## Grad-CAM

![grad-cam](images/gradcam.png)

- 일부 이미지에서 폐가 아니라 횡격막 아래쪽이나 이미지 모서리(마커, 튜브)를 보고 판단함
- 데이터 편향 때문에 shortcut을 학습했을 가능성 있음

## 다음에 해볼 것

- 임계값 조정으로 Recall / Specificity 균형 맞추기
- 폐 영역 중심으로 crop해서 다시 학습
- 다른 backbone(DenseNet 등)과 비교
