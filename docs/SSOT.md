# stt-wrapper-sweep SSOT

이 문서는 정본 색인이다. 세부 운영 규칙은 아래 문서 중 하나에만 둔다.

| topic | canonical document |
|---|---|
| 현재 구조, 모듈 책임, 파이프라인 | [ops/architecture.md](ops/architecture.md) |
| 평가셋, judge metric, 실행 환경 | [ops/eval-contract.md](ops/eval-contract.md) |
| DecodeOptions search surface, frozen base, anchor | [ops/parameters.md](ops/parameters.md) |
| LLM 기반 파라미터 스윕 | [ops/llm-sweep.md](ops/llm-sweep.md) |
| Bayesian/Optuna 기반 파라미터 스윕 | [ops/bayesian-sweep.md](ops/bayesian-sweep.md) |
| 산출물, crash recovery, 민감정보 | [ops/records.md](ops/records.md) |
| 실험 결과 리포트 | `docs/reports/` |
| 개발 기록, 과거 설계/리뷰/리포트 | `docs/dev/` |

## 원칙

- 운영 기준은 `docs/ops/` 문서와 현재 코드가 소유한다.
- `docs/dev/`는 과거 판단과 구현 이력이다. 현재 운영 절차로 쓰지 않는다.
- 문서끼리 충돌하면 이 색인이 가리키는 `docs/ops/` 문서를 우선한다.
- 코드 동작이 바뀌면 관련 `docs/ops/` 문서와 이 색인을 함께 갱신한다.

## Development Archive

- [dev/sweep_design.md](dev/sweep_design.md)
- [dev/implementation_plan.md](dev/implementation_plan.md)
- [dev/implementation_review.md](dev/implementation_review.md)
- [dev/evaluation_scorecard_plan.md](dev/evaluation_scorecard_plan.md)
- [dev/evaluation_scorecard_checklist.md](dev/evaluation_scorecard_checklist.md)
- [dev/reports/2026-06-12_1430_phase1_random_progress.md](dev/reports/2026-06-12_1430_phase1_random_progress.md)
