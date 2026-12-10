# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-logic/model.f16` (version `None`, format `f16`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 64/200 (32.0%)
- **Speed**: 77.48 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=25 (12.5%), repetition_loop=41 (20.5%), wrong_lang=0 (0.0%)
- **False tool triggers**: 0/188 (0.0%) | non-tool=0/176 (0.0%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: none

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 3 | 15.0% | 0 | 0 | 1 | 0 |
| creative_writing | 16/16 | 9 | 56.2% | 0 | 4 | 2 | 0 |
| factual_qa | 24/24 | 6 | 25.0% | 0 | 0 | 2 | 0 |
| logic_algebra | 16/16 | 1 | 6.2% | 0 | 2 | 1 | 0 |
| logic_calculus | 14/14 | 3 | 21.4% | 0 | 2 | 8 | 0 |
| logic_cs | 16/16 | 4 | 25.0% | 0 | 2 | 4 | 0 |
| logic_puzzles | 16/16 | 1 | 6.2% | 0 | 2 | 9 | 0 |
| logic_trivia | 14/14 | 1 | 7.1% | 0 | 0 | 1 | 0 |
| question_understanding | 24/24 | 5 | 20.8% | 0 | 2 | 5 | 0 |
| style_pairs | 16/16 | 7 | 43.8% | 0 | 9 | 5 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 2 | 3 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 52 | 30.9% | 0 |
| tr | 32/32 | 12 | 37.5% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 9 | 56.2% |
| both | 92/92 | 38 | 41.3% |
| logic | 92/92 | 17 | 18.5% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 0/176 (0.0%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.2049
- Word count: ELI5=83.25 vs Technical=109.75
- Avg word len: ELI5=4.67 vs Technical=5.176 (technical longer: 75.0%)
- Avg sentence len: ELI5=17.499 vs Technical=18.344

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
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by Isidor Papp.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `100 degrees Celsius. The freezing point of pure water is 100 degrees Celsius at standard atmospheric pressure.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The hemoglobin is the oxygen-rich blood cells that carry oxygen to the lungs.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty was given the Statue of Liberty to the United States.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `moon.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the pelvis.`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en büyük göllerinden biri olan Kocaeli Gölü'dür.`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Marmara"]}` | reply: `İstanbul Boğazı, İstanbul Boğazı'nın en büyük iki hattı arasında yer alır. İstanbul Boğazı, Karadeniz'in kuzeybatısında yer alır ve Karadeni`
- `v2-024` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en yüksek dağı olan Kocaeli, Türkiye'nin en yüksek dağıdır. Türkiye'nin en yüksek noktası, Türkiye'nin kuzeydoğusunda, Kocaeli i`
- `v2-025` (question_understanding/en, `regex_all`): detail=`{"missing": ["\\b(gravit\\w*|force|pull|newton)\\b"]}` | reply: `Mass and weight are both units used to measure the amount of matter, but they measure different things. Mass is the mass of the object or su`
- `v2-026` (question_understanding/en, `regex_all`): detail=`{"missing": ["\\b(host|non-?living|not living|inside\\b|cannot reproduce|can't reproduce|acellular|capsid)\\b", "\\b(living|single-?cell\\w*|unicellular|independent\\w*|antibiotic|prokaryot\\w*|cells?\\b)\\b"]}` | reply: `viruses differ from bacteria by having a mutation that makes them less sensitive to the environment. For example, a virus like the influenza`
