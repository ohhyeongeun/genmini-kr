# genmini-kr

[![CI](https://github.com/ohhyeongeun/genmini-kr/actions/workflows/ci.yml/badge.svg)](https://github.com/ohhyeongeun/genmini-kr/actions/workflows/ci.yml)

**VAE, GAN, 확산 모델**을 GPU 없이 1~2분 만에 학습하고 같은 기준으로 비교하는 실습 도구입니다.

*Train a VAE, a GAN and a diffusion model on your CPU in a couple of minutes, and compare them side by side (Korean UI).*

<img src="docs/report.png" width="760" alt="진짜 손글씨와 세 모델이 생성한 숫자, 정확도와 분포 거리 비교표">

## 실행

Python 3.11 이상이 필요합니다.

```bash
pip install git+https://github.com/ohhyeongeun/genmini-kr
genmini compare
```

`genmini-output/report.html`에 생성 이미지, 비교표, 학습 곡선, 잡음이 숫자로 바뀌는 과정, 두 글씨체 사이의 변화가 담깁니다. 데이터(8×8 손글씨 숫자 1,797장)는 scikit-learn에 들어 있어 따로 받지 않습니다.

Linux에서는 `pip install torch --index-url https://download.pytorch.org/whl/cpu`를 먼저 실행하면 용량이 큰 GPU용 파일을 받지 않습니다.

학습한 모델로 원하는 숫자를 그릴 수도 있습니다.

```bash
genmini draw 20251225 --model genmini-output/gan.pt
```

<img src="docs/draw.png" width="420" alt="GAN이 그린 20251225 네 줄">

## 세 모델의 차이

| | 배우는 방법 | 코드 |
|---|---|---|
| VAE | 이미지를 확률 분포로 압축했다가 복원 | `VAE.losses`: 재구성 손실 + KL |
| GAN | 생성자와 판별자가 경쟁 | `discriminator_loss`, `generator_loss` |
| 확산 모델 | 섞인 잡음을 맞히고, 조금씩 걷어 내며 생성 | `add_noise`, `sample` |

세 모델 모두 [`models.py`](src/genmini/models.py) 한 파일에 있습니다. 모두 숫자 라벨을 조건으로 받으므로 원하는 숫자를 지정할 수 있습니다.

## 평가 기준

| 항목 | 의미 |
|---|---|
| 정확도 | 별도의 분류기(SVM)가 요청한 숫자로 읽은 비율 |
| 분포 거리 | 학습에 쓰지 않은 진짜 이미지와의 프레셰 거리. 작을수록 비슷함 |
| 다양성 | 같은 숫자끼리의 차이. 진짜가 1 |
| 복사 비율 | 학습 이미지를 거의 그대로 베낀 비율. 진짜 이미지도 약 1% |

정확도만 보면 안 됩니다. VAE는 정확도가 가장 높아도 다양성이 낮을 수 있습니다.

## 한계

- 원리를 익히기 위한 작은 모델입니다. 8×8 흑백 숫자만 다루며 사진 생성에는 쓸 수 없습니다.
- 분포 거리는 픽셀에서 바로 계산하므로 논문의 FID 값과 비교할 수 없습니다.
- 결과는 `--seed`와 컴퓨터에 따라 조금씩 달라집니다. 모델 크기도 서로 달라, 이 결과로 어떤 방식이 항상 더 낫다고 말할 수는 없습니다.

## 개발

```bash
git clone https://github.com/ohhyeongeun/genmini-kr
cd genmini-kr
pip install -e ".[dev]"
ruff check .
pytest
```

## 출처와 라이선스

생성형 AI 입문 강의의 주제(VAE, GAN, 확산 모델)에서 출발해 PyTorch로 새로 작성한 독립 프로젝트입니다. 강의 자료는 포함하지 않으며, 강의 제공 기관과 관련이 없습니다.

- VAE: [Kingma & Welling, 2013](https://arxiv.org/abs/1312.6114)
- GAN: [Goodfellow et al., 2014](https://arxiv.org/abs/1406.2661), 조건부 GAN: [Mirza & Osindero, 2014](https://arxiv.org/abs/1411.1784)
- 확산 모델: [Ho et al., 2020](https://arxiv.org/abs/2006.11239), 코사인 스케줄: [Nichol & Dhariwal, 2021](https://arxiv.org/abs/2102.09672)
- 데이터: [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)

[MIT License](LICENSE)
