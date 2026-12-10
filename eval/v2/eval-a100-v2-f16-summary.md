# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-v2s/model.f16` (version `None`, format `f16`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 61/200 (30.5%)
- **Speed**: 72.99 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=28 (14.0%), repetition_loop=42 (21.0%), wrong_lang=0 (0.0%)
- **False tool triggers**: 1/188 (0.5%) | non-tool=1/176 (0.6%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: design=1

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 4 | 20.0% | 0 | 0 | 0 | 0 |
| creative_writing | 16/16 | 6 | 37.5% | 0 | 3 | 3 | 0 |
| factual_qa | 24/24 | 3 | 12.5% | 0 | 0 | 3 | 0 |
| logic_algebra | 16/16 | 1 | 6.2% | 0 | 1 | 3 | 0 |
| logic_calculus | 14/14 | 4 | 28.6% | 0 | 4 | 9 | 0 |
| logic_cs | 16/16 | 3 | 18.8% | 0 | 4 | 5 | 0 |
| logic_puzzles | 16/16 | 3 | 18.8% | 0 | 4 | 8 | 0 |
| logic_trivia | 14/14 | 0 | 0.0% | 0 | 0 | 0 | 0 |
| question_understanding | 24/24 | 6 | 25.0% | 0 | 1 | 5 | 0 |
| style_pairs | 16/16 | 7 | 43.8% | 0 | 9 | 5 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 2 | 1 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 51 | 30.4% | 0 |
| tr | 32/32 | 10 | 31.2% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 6 | 37.5% |
| both | 92/92 | 37 | 40.2% |
| logic | 92/92 | 18 | 19.6% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 1/176 (0.6%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.1545
- Word count: ELI5=75.75 vs Technical=111.875
- Avg word len: ELI5=4.63 vs Technical=5.108 (technical longer: 87.5%)
- Avg sentence len: ELI5=16.331 vs Technical=19.916

## Sample Failures (up to 20)

- `v2-001` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Venus has the Great Red Spot.`
- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `glucose.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Mediterranean Sea lies between Africa and Australia.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the liver.`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `James Clerk.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Nairobi.`
- `v2-010` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Sahara Desert contains the Sahara Desert.`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star in our solar system is asteroid 1973 A.M. This is the brightest star in our solar system.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The element with atomic number 6 has atomic number 6.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by Raymond Briggs.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `100°C.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The hemoglobin is the oxygen-producing unit of the blood cells.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty was gifted the Statue of Liberty to the United States.`
- `v2-017` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `heat.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The atmospheric pressure is the pressure that is released by atmospheric particles.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the pelvis.`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en derin gölü olan Kocaeli'dir.`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Karadeniz", "Marmara"]}` | reply: `İstanbul Boğazı, Türkiye'nin en uzun ve en dar boğazıdır. Boğazın en dar noktası, İstanbul Boğazı'nın en iç noktası olan Kocaeli Boğazı'dır.`
- `v2-023` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Cumhuriyet, Cumhuriyet'in ilan edildiği tarihten itibaren 15 yıl boyunca Cumhuriyet'in ilan edilmesine karar verdi. Cumhuriyet, Cumhuriyet'i`
