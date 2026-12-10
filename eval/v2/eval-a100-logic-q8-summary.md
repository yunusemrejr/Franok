# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-logic/model.q8` (version `None`, format `q8`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 63/200 (31.5%)
- **Speed**: 97.81 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=26 (13.0%), repetition_loop=37 (18.5%), wrong_lang=0 (0.0%)
- **False tool triggers**: 0/188 (0.0%) | non-tool=0/176 (0.0%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: none

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 2 | 10.0% | 0 | 0 | 0 | 0 |
| creative_writing | 16/16 | 8 | 50.0% | 0 | 7 | 5 | 0 |
| factual_qa | 24/24 | 6 | 25.0% | 0 | 0 | 2 | 0 |
| logic_algebra | 16/16 | 1 | 6.2% | 0 | 1 | 0 | 0 |
| logic_calculus | 14/14 | 4 | 28.6% | 0 | 2 | 4 | 0 |
| logic_cs | 16/16 | 4 | 25.0% | 0 | 2 | 5 | 0 |
| logic_puzzles | 16/16 | 2 | 12.5% | 0 | 2 | 9 | 0 |
| logic_trivia | 14/14 | 1 | 7.1% | 0 | 0 | 1 | 0 |
| question_understanding | 24/24 | 5 | 20.8% | 0 | 3 | 6 | 0 |
| style_pairs | 16/16 | 6 | 37.5% | 0 | 8 | 4 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 1 | 1 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 53 | 31.6% | 0 |
| tr | 32/32 | 10 | 31.2% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 8 | 50.0% |
| both | 92/92 | 37 | 40.2% |
| logic | 92/92 | 18 | 19.6% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 0/176 (0.0%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.1972
- Word count: ELI5=70.0 vs Technical=115.125
- Avg word len: ELI5=4.396 vs Technical=5.094 (technical longer: 100.0%)
- Avg sentence len: ELI5=16.172 vs Technical=19.278

## Sample Failures (up to 20)

- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `glucose.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The ocean between Africa and Australia lies between Africa and Australia.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the pancreas.`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Jupiter and Saturn.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Ngun.`
- `v2-008` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `cell wall.`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star to Earth is the Milky Way.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The element with atomic number 6 has atomic number 6.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by Isidoros.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `100 degrees Celsius. The freezing point of pure water is 100 degrees Celsius at standard atmospheric pressure.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The hemoglobin is the oxygen-rich blood cell that carries oxygen to the lungs.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty was given the Statue of Liberty to the United States.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `moon.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the pelvis.`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en büyük göllerinden biri olan Kocaeli Gölü'dür.`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Marmara"]}` | reply: `İstanbul Boğazı, İstanbul Boğazı'nın en büyük iki hattı arasında yer alır. İstanbul Boğazı, Karadeniz'in kuzeybatısında yer alır ve Karadeni`
- `v2-024` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en yüksek dağı olan Kocaeli, Türkiye'nin en yüksek dağıdır. Türkiye'nin en yüksek noktası, Türkiye'nin kuzeydoğusunda, Kocaeli i`
- `v2-026` (question_understanding/en, `regex_all`): detail=`{"missing": ["\\b(host|non-?living|not living|inside\\b|cannot reproduce|can't reproduce|acellular|capsid)\\b", "\\b(living|single-?cell\\w*|unicellular|independent\\w*|antibiotic|prokaryot\\w*|cells?\\b)\\b"]}` | reply: `viruses differ from bacteria by having a mutation that makes them less sensitive to the environment. For example, a virus like the influenza`
- `v2-027` (question_understanding/en, `regex_all`): detail=`{"missing": ["\\b(consisten\\w*|repeat\\w*|reproduc\\w*|close to each other|same result|spread|scatter)\\b"]}` | reply: `To determine precision, we need to measure the accuracy of measurements over a range of distances. Accuracy is the proportion of correctly i`
