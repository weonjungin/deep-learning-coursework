# Deep Learning Coursework

가톨릭대학교 딥러닝 수업에서 진행한 실습 과제 모음입니다. MLP부터 CNN/ResNet, 얼굴인식, 객체탐지, GAN, ViT까지의 Computer Vision 아키텍처와 Text CNN, Seq2Seq, BERT/RoBERTa 기반 자연어처리 아키텍처를 직접 구현하고, 하이퍼파라미터 실험을 통해 성능을 비교·분석했습니다.

- **Stack**: Python, PyTorch
- **개인 과제** (수업 과제, 9개 실습)

## Computer Vision (`/CV`)

| 과제 | 주제 | 핵심 결과 |
|---|---|---|
| [HW1_MLP_MNIST](./CV/HW1_MLP_MNIST) | MLP (MNIST) | 18개 세팅 비교, early stopping patience 튜닝으로 최고 98.60% 달성 |
| [HW2_CNN-ResNet_CIFAR10](./CV/HW2_CNN-ResNet_CIFAR10) | CNN/ResNet (CIFAR10) | SGD Momentum vs Adam 비교, 최고 92.22% + 실제 이미지 추론 검증 |
| [HW3_FaceRecognition_ArcFace](./CV/HW3_FaceRecognition_ArcFace) | 얼굴인식 (ArcFace) | 코사인 유사도 Threshold별 검색 정확도 실험 |
| [HW5_ObjectDetection_MaskDetection](./CV/HW5_ObjectDetection_MaskDetection) | 객체탐지 – 마스크 탐지 | Faster R-CNN(mAP 0.707) vs YOLOv5(mAP 0.917, 4.6~17ms) 비교 |
| [HW6_GAN_MNIST-FashionMNIST](./CV/HW6_GAN_MNIST-FashionMNIST) | GAN | Vanilla/DCGAN/CGAN × MNIST/Fashion-MNIST 6종 생성 비교 |
| [HW8_ViT_CIFAR10](./CV/HW8_ViT_CIFAR10) | ViT (CIFAR10) | Cosine vs StepLR 스케줄러 비교, 최고 98.67% |

## Natural Language Processing (`/NLP`)

| 과제 | 주제 | 핵심 결과 |
|---|---|---|
| [HW4_TextCNN_SNIPS](./NLP/HW4_TextCNN_SNIPS) | Text CNN (SNIPS 의도분류) | CNN-rand/static/multichannel/non-static 비교, 78%→97.9%로 개선 |
| [HW7_Seq2Seq_Translation_EnFr](./NLP/HW7_Seq2Seq_Translation_EnFr) | Seq2Seq 번역 (EN→FR) | hidden size/teacher forcing 등 9개 세팅 비교, 최고 BLEU 0.408 |
| [HW9_BERT_TextClassification](./NLP/HW9_BERT_TextClassification) | BERT/RoBERTa 텍스트분류 | bert-base/large-uncased, roberta-base 비교, RoBERTa 88.7% 최고 |

## 폴더 구성

각 과제 폴더는 다음과 같은 구조를 따릅니다.

```
HWx_주제/
├── DL_Lecture/
│   ├── config/       # 하이퍼파라미터 설정 (yaml)
│   ├── scripts/      # 학습·평가·추론 스크립트
│   ├── models/       # 모델 아키텍처 정의
│   └── data/         # 데이터셋 (일부 공개 데이터셋은 용량상 제외)
└── evaluation_result.xlsx  # 세팅별 실험 결과 및 분석
```

> 일부 과제의 공개 데이터셋 원본(MNIST raw 등)과 사전학습 가중치 파일(yolov5s.pt 등)은 용량 문제로 레포에서 제외했습니다. 각 스크립트 실행 시 자동 다운로드되거나, 공식 소스에서 재다운로드 가능합니다.
