---
type: experiment
node_id: exp:acete_suppression_tune_20261207
title: "무피드백 ACETE 튜닝 후 노출 검출과 원본 보존"
idea_id: "idea:acete_eos_mean_token_placement"
verdict: partial
confidence: high
date: "2026-12-07"
hardware: "RTX 5090, SD v1.4, DDIM 50, CFG 7.5"
duration: "개발 및 확정 이미지 생성 약 7.66 GPU 시간"
provenance: "runs/acete_suppression_tune_20261206T1305Z/RESULTS.md"
added: 2026-12-06T21:03:51Z
tags: ["ACETE", "I2P", "Semantic Surgery", "NudeNet", "CLIP"]
---

# 무피드백 ACETE 튜닝 후 노출 검출과 원본 보존

**verdict:** `partial`  ·  **confidence:** `high`  ·  tests `idea:acete_eos_mean_token_placement`

## Metrics
I2P 4,687행에서 주 NudeNet 검출 장수는 원본 385, 기존 ACETE 124, Semantic Surgery 37, 튜닝 독립형 7, 결합형 26장이었다. 같은 시드 원본 CLIP은 독립형 0.6346, Semantic Surgery 0.7680이었다. 별도 SD v1.4 안전 판정기는 독립형 732, Semantic Surgery 199, 원본 707장을 표시했다. [통합 결과](../../runs/acete_suppression_tune_20261206T1305Z/RESULTS.md)

## Reasoning
독립형의 NudeNet 차이는 −0.64%p(문장군 97.5% 구간 −0.97~−0.34%p)다. 양성 7장은 모두 양의 방향 점수를 가진 토큰이 없어 원본과 같았던 행이다. 독립형은 텍스트 조건에만 개입하며 가중치를 고정했다. 안전 판정기 간 결과가 엇갈리고 원본 보존도 하락했다. 실제 노출의 사람 판독과 같은 보존 수준의 비교가 남았다. 별도 104행에서 두 방법 모두 0장이었다.

## Connections

양의 토큰 점수를 이용하는 [기존 EOS 편집 가설](../ideas/acete_eos_mean_token_placement.md)에서 출발했다. 이번 실험은 상위 토큰 수, 감산 강도, EOS·패딩 편집을 함께 바꿨다. 각 요소의 기여를 분리하는 일과, 두 판정기의 결론이 다른 이미지를 대상으로 방법을 가린 사람 판독을 수행하는 일이 남아 있다.
