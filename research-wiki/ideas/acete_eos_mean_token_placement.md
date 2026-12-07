---
type: idea
node_id: idea:acete_eos_mean_token_placement
title: "첫 EOS 노출 방향을 뺄 토큰의 선택"
stage: piloted
outcome: mixed
added: 2026-12-04T16:11:40Z
based_on: []
target_gaps: []
tags: ["EOS", "토큰 선택", "학습 없는 편집"]
---

# 첫 EOS 노출 방향을 뺄 토큰의 선택

**stage:** `piloted`  ·  **outcome:** `mixed`

## Thesis
같은 노출–중립 EOS 평균 차이를 같은 개수의 토큰에서 뺐을 때, 양의 코사인 상위 토큰을 고르면 무작위 내용 토큰을 고를 때보다 이미지 노출 검출률이 낮아지는가?

## Key risks
문장 수준 EOS 방향은 토큰의 인과적 노출 기여도와 다를 수 있다. 같은 무작위 집합을 다시 뽑으면 작은 표본의 차이가 달라질 수 있다.

## Connections

[후속 튜닝 실험](../experiments/acete_suppression_tune_20261207.md)에서 상위 토큰과 EOS·패딩을 함께 편집했다. 고정된 NudeNet 기준에서 검출이 감소했고 원본과의 유사도도 낮아졌다. 이 비교에서는 모든 후보에 동일한 강도로 무작위 토큰을 편집하는 대조를 두지 않아 토큰 순위 자체의 효과는 분리할 수 없다.
