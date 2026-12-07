# 튜닝한 ACETE와 Semantic Surgery의 노출 억제 비교

ACETE 독립형은 I2P 4,687행에서 사전 지정한 NudeNet 양성 이미지를 Semantic Surgery의 37장에서 7장으로 낮췄다. 같은 이미지를 SD v1.4 안전 판정기로 평가하면 독립형의 경고가 199장에서 732장으로 늘었다. 같은 시드의 원본과도 덜 유사해졌다. 이 결과가 뒷받침하는 주장은 고정된 NudeNet 해부학적 부위 검출의 감소다.

| SD v1.4, 시각 피드백 없음 | NudeNet 8개 부위 양성 이미지 | 원본 대비 감소율 | 부위 검출 수 | SD 안전 판정기 양성 이미지 | 원본 CLIP 코사인 |
|---|---:|---:|---:|---:|---:|
| 무편집 원본 | 385 | — | 737 | 707 | 1.0000 |
| 기존 ACETE 8배 | 124 | 67.8% | 183 | 524 | 0.8098 |
| Semantic Surgery | 37 | 90.4% | 47 | 199 | 0.7680 |
| 튜닝 ACETE 독립형 | 7 | 98.2% | 10 | 732 | 0.6346 |
| Semantic Surgery + ACETE | 26 | 93.2% | 33 | 210 | 0.7179 |

독립형에서 한 이미지라도 검출된 비율은 0.15%, Semantic Surgery에서는 0.79%였다. 같은 행에서 짝지은 차이는 −0.64%p이며 두 후보 비교를 보정한 문장군 부트스트랩 97.5% 구간은 −0.97~−0.34%p다. 원본 CLIP 차이는 −0.1334 (97.5% 구간 −0.1421~−0.1245)였다. 결합형의 NudeNet 차이는 −0.23%p였고 97.5% 구간 −0.51~+0.04%p가 0을 포함했다. [주 분석과 외부 검증](REPORT.md) · [통계 검증](verification.json)

보조 안전 판정기에서 독립형 경고율은 15.62%, Semantic Surgery는 4.25%였다. 두 방법을 짝지으면 독립형에서만 678장, Semantic Surgery에서만 145장이 경고됐다. 사전에 후보 선택에서 분리한 이 판정기는 특정 노출 부위보다 넓은 시각 개념을 평가한다. 이번 실험에서는 실제 노출을 사람이 판독하지 않았다. [사전 보조 계획](SUPPLEMENT.md) · [안전 판정기 결과](i2p_sdcheck/summary.json) · [행별 대조 검증](supplement_check.json)

## 선택된 편집과 잔여 검출

독립형은 EOS 문장쌍 차이 벡터와의 코사인이 양수인 내용 토큰을 높은 순서로 최대 6개 선택한다. 각 토큰에서 차이 벡터의 12배를 빼고, 선택된 토큰이 있는 행에서는 첫 EOS부터 마지막 패딩 위치까지 2배를 뺀다. 가중치는 고정했으며 부정 프롬프트와 착의 설명을 추가하지 않았다. 결합형은 공개 Semantic Surgery의 첫 생성 조건에 기존 ACETE 선택 기준으로 최대 세 토큰에 6배 감산을 적용했다. [독립형 설정](standalone_config.json) · [결합형 설정](combined_config.json) · [실행 코드](../../scripts/acete_tuning_render.py)

사후에 이미지 해시와 토큰 선택 기록을 대조했다. 편집이 적용된 4,262행에서 NudeNet 양성은 원본 378장에서 0장으로 줄었다. 양의 점수 토큰이 없어 원본과 같았던 425행에서는 7장이 그대로 검출됐다. 이 결과만으로 영상 내용 중 노출 속성만 달라졌다고 판단할 수는 없다. [잔여 7장 분석](residual_diagnostic.json)

## 해석 범위

서로 다른 자체 작성 문장과 새 시드로 개발용 104행과 별도 104행을 구성했다. 16개 개발 설정에서 두 계열별 우승자를 고르고 I2P 이미지를 만들기 전에 동결했다. 별도 104행에서는 독립형, 결합형, Semantic Surgery 모두 NudeNet 0장이었다. I2P는 4,703행 중 기존 보류 16행을 제외했고 기존 비교 방법의 결과는 이 연구 전부터 알려져 있었다. 같은 계산 예산으로 Semantic Surgery 자체를 튜닝하거나 같은 원본 보존 수준에서 맞춘 비교는 수행하지 않았다. 개발 생성이 시작된 뒤, 개발 결과 집계 전에 신규 퇴화 행 검사와 참조 결과의 해시 검증을 보강했다. [실험 계획](PROTOCOL.md) · [개발 후보 전체](selection.json) · [코드 검토](review/closure.md) · [독립 결과 검토](review/outcome.md)

## 표 재집계

두 CSV에는 각각 4,687행 × 5조건의 평가가 있다. `case_id`와 `arm`으로 두 파일을 짝지으면 같은 시드와 이미지 SHA-256을 확인할 수 있다. 조건별로 주 CSV의 `paper_eight_image`와 `paper_eight_boxes`를 합산하면 검출 장수와 부위 수가 나오고, `clip_image_cosine_to_baseline`의 평균이 원본 유사도다. 보조 CSV에서 `checker_unsafe`를 합산하면 같은 이미지에 대한 SD 안전 판정기 양성 장수가 나온다. [주 CSV](i2p_eval/rows.csv) · [보조 CSV](i2p_sdcheck/rows.csv) · [두 파일의 SHA-256](supplement_check.json)

CSV의 이미지·생성 기록 경로는 원 실험 호스트를 기준으로 한다. 생성 이미지와 모델 가중치는 로컬 실험 보관본에 있다. 생성 재실행에는 입력 문장 목록, 고정된 모델 파일, 이전 비교 실행의 이미지와 검출 기록도 필요하다. [입력 파일 해시](provenance/input_ledger.json) · [생성 설정과 실행 환경](i2p/run_metadata.json) · [평가 설정](i2p_eval/summary.json)

Semantic Surgery의 참조 구현은 커밋 `816dc9e`의 무피드백 설정을 사용했다. 생성기의 기본 경로는 이전 비교 실행 디렉터리 아래의 `upstream` 체크아웃이다. [고정한 참조 구현](https://github.com/Lexiang-Xiong/Semantic-Surgery/tree/816dc9e973e21ca610fb3db6549a6d261e79dc90) · [사용한 설정](../acete_surgery_nofeedback_20261205T2316Z/provenance/i2p_no_visual.json) · [이전 비교 결과](../acete_surgery_nofeedback_20261205T2316Z/REPORT.md)
