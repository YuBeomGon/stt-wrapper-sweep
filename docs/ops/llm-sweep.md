# LLM Sweep

LLM sweep은 LLM이 다음 config를 제안하고, 하니스가 그 config 1개를 full eval로 평가하는 운영 방식이다.

공통 계약:

- 평가/metric: [eval-contract.md](eval-contract.md)
- 파라미터: [parameters.md](parameters.md)
- record/recovery: [records.md](records.md)

## 규칙

- search params만 바꾼다.
- 한 번에 config 1개만 평가한다.
- full eval만 실행한다.
- 운영 run은 background로 실행한다.
- `per_file.tsv`, `srt/`, `segments.tsv` 전체를 읽지 않는다.
- 판단은 summary, `metrics.json`의 aggregate, 필요한 경우 짧은 `worst_files` snippet만 사용한다.

## 기본 명령

```bash
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop --list-experiments
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop --experiment <name> --summary
```

anchor JSON:

```bash
cat > /tmp/iter000.json <<'JSON'
{
  "beam_size": 5,
  "nbest_k": 5,
  "patience": 2.0,
  "length_penalty": 1.0,
  "repetition_penalty": 1.0,
  "no_repeat_ngram_size": 0,
  "logprob_threshold": -1.0,
  "compression_ratio_threshold": 2.4,
  "context_policy": "confidence_gated",
  "max_context_tokens": 200,
  "temperature_fallback_idx": 2,
  "fallback_sampling_topk": 0,
  "language_policy": "per_window_confident",
  "language_override_prob": 0.7,
  "suppress_cjk_kana": false,
  "align_tail_trim": true,
  "align_prob_floor": 0.3,
  "align_min_run": 8
}
JSON
```

background run:

```bash
EXP=phase-llm-001
mkdir -p "experiments/$EXP"
nohup /home/jake/anaconda3/bin/python3 -m sweep.llm_loop \
  --experiment "$EXP" \
  --params-file /tmp/iter000.json \
  --run-id iter000 \
  --note "anchor sanity" \
  > "experiments/$EXP/iter000.log" 2>&1 &
```

## 반복 절차

1. `--summary`로 history와 best를 본다.
2. `cer_micro`, `cer_by_date`, `scorecard`의 robust/event/length signal, timing을 확인한다.
3. 필요할 때만 `worst_files`의 짧은 ref/hyp snippet과 `audio`/`seg` aggregate를 본다.
4. 한 knob 또는 tight group만 바꾼다.
5. 다음 `iterNNN`을 full eval로 실행한다.
6. checkpoint마다 `experiments/<experiment>/journal.md`에 관찰과 가설을 남긴다.
7. 3-4회 개선이 없으면 멈추거나 탐색 방향을 바꾼다.

`--summary`의 `band`가 `NOISE`인 변화는 knob 승리로 해석하지 않는다. `MEANINGFUL`인
개선만 `best.json`을 갱신한다. threshold 미만의 근접 결과는 `near_best.jsonl`에 남긴다.

`boot`는 best run과 후보 run의 per-file paired bootstrap 결과다.

- `overlap`: 파일 표본 불확실성 관점에서 차이가 명확하지 않음
- `worse`: best보다 유의하게 나쁨
- `better`: best보다 유의하게 좋음. 이 경우에도 best 갱신은 noise threshold 정책을 따른다
- `same`: best 자신 또는 사실상 동일 delta

## Diagnostics

`metrics.json`에는 transcript 전체를 읽지 않고도 난이도를 볼 수 있는 aggregate가 있다.

- `audio_summary`: dataset-level speech rate, pause ratio, longest voiced run
- `segment_confidence`: logprob p10/p50, low-confidence segment count, speed tercile별 logprob
- `scorecard.robust_cer`: outlier 제외 CER, trimmed mean, p50/p90/max
- `scorecard.edit_events`: insertion/deletion/substitution event 수와 최대 event
- `scorecard.length` / `repeat` / `hallucination` / `mode_signals`: record-only 진단 신호
- `--summary boot`: best 대비 per-file paired bootstrap diagnostic
- `worst_files[].audio`: worst file의 audio profile
- `worst_files[].seg`: worst file의 segment summary

`segments.tsv`는 record-only다. LLM 판단용으로 전체를 읽지 않는다.
`scorecard.mode_signals`는 objective가 아니라 다음 후보 설계용 신호다.

## Maintenance

기존 run에 scorecard가 없으면 현재 experiment 기준으로 backfill한다.

```bash
/home/jake/anaconda3/bin/python3 -m sweep.llm_loop \
  --experiment <name> \
  --backfill-scorecards
```

Bayesian trial artifact는 공통 backfill 모듈을 직접 실행한다.

```bash
/home/jake/anaconda3/bin/python3 -m sweep.backfill_scorecards \
  --trials-root sweep/results/<campaign>/trials
```
