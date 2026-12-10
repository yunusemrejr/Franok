# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-logic/model.q4` (version `None`, format `q4`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 59/200 (29.5%)
- **Speed**: 134.72 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=21 (10.5%), repetition_loop=34 (17.0%), wrong_lang=0 (0.0%)
- **False tool triggers**: 0/188 (0.0%) | non-tool=0/176 (0.0%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: none

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 4 | 20.0% | 0 | 0 | 1 | 0 |
| creative_writing | 16/16 | 5 | 31.2% | 0 | 7 | 7 | 0 |
| factual_qa | 24/24 | 4 | 16.7% | 0 | 0 | 0 | 0 |
| logic_algebra | 16/16 | 1 | 6.2% | 0 | 2 | 6 | 0 |
| logic_calculus | 14/14 | 3 | 21.4% | 0 | 2 | 5 | 0 |
| logic_cs | 16/16 | 4 | 25.0% | 0 | 0 | 1 | 0 |
| logic_puzzles | 16/16 | 4 | 25.0% | 0 | 0 | 5 | 0 |
| logic_trivia | 14/14 | 0 | 0.0% | 0 | 0 | 0 | 0 |
| question_understanding | 24/24 | 4 | 16.7% | 0 | 1 | 4 | 0 |
| style_pairs | 16/16 | 6 | 37.5% | 0 | 9 | 5 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 0 | 0 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 52 | 30.9% | 0 |
| tr | 32/32 | 7 | 21.9% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 5 | 31.2% |
| both | 92/92 | 36 | 39.1% |
| logic | 92/92 | 18 | 19.6% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 0/176 (0.0%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.1777
- Word count: ELI5=70.5 vs Technical=115.875
- Avg word len: ELI5=4.586 vs Technical=5.026 (technical longer: 87.5%)
- Avg sentence len: ELI5=15.419 vs Technical=19.078

## Sample Failures (up to 20)

- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `glucose. Plants take in glucose during photosynthesis. Plants use glucose to make energy for energy.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The ocean between Africa and Australia lies between Africa and Australia.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the pancreas.`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Jupiter and Saturn.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Chowen.`
- `v2-008` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `cell wall.`
- `v2-009` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The SI unit of electric current is the ampermeter.`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star to Earth is the Milky Way.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The element with atomic number 6 is uranium.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by Robert Graves.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `100 degrees Celsius. The freezing point of pure water is 100 degrees Celsius at standard atmospheric pressure.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `H2CO2.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty was gifted the Statue of Liberty to the United States.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `mass.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the pelvis.`
- `v2-020` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye Büyük Millet Meclisi (TBMM) (1921), Türkiye Cumhuriyeti'nin 19.`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en büyük göllerinden biri olan Kocaeli Gölü'dür.`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Marmara"]}` | reply: `İstanbul Boğazı, Türkiye'nin Karadeniz Bölgesi'nde yer alan bir boğazdır. Karadeniz Bölgesi'nin en büyük ikinci boğazıdır.`
- `v2-024` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en yüksek dağı olan Kocaeli, Türkiye'nin en yüksek yüksek dağıdır.`
