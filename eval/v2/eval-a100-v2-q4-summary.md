# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-v2/model.q4` (version `None`, format `q4`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 61/200 (30.5%)
- **Speed**: 104.31 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=30 (15.0%), repetition_loop=42 (21.0%), wrong_lang=0 (0.0%)
- **False tool triggers**: 0/188 (0.0%) | non-tool=0/176 (0.0%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: none

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 3 | 15.0% | 0 | 2 | 0 | 0 |
| creative_writing | 16/16 | 4 | 25.0% | 0 | 4 | 5 | 0 |
| factual_qa | 24/24 | 4 | 16.7% | 0 | 1 | 4 | 0 |
| logic_algebra | 16/16 | 1 | 6.2% | 0 | 0 | 4 | 0 |
| logic_calculus | 14/14 | 3 | 21.4% | 0 | 5 | 11 | 0 |
| logic_cs | 16/16 | 4 | 25.0% | 0 | 2 | 2 | 0 |
| logic_puzzles | 16/16 | 4 | 25.0% | 0 | 4 | 10 | 0 |
| logic_trivia | 14/14 | 2 | 14.3% | 0 | 0 | 1 | 0 |
| question_understanding | 24/24 | 3 | 12.5% | 0 | 2 | 3 | 0 |
| style_pairs | 16/16 | 9 | 56.2% | 0 | 9 | 2 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 1 | 0 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 51 | 30.4% | 0 |
| tr | 32/32 | 10 | 31.2% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 4 | 25.0% |
| both | 92/92 | 34 | 37.0% |
| logic | 92/92 | 23 | 25.0% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 0/176 (0.0%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.161
- Word count: ELI5=81.125 vs Technical=112.25
- Avg word len: ELI5=4.518 vs Technical=4.954 (technical longer: 87.5%)
- Avg sentence len: ELI5=17.07 vs Technical=21.657

## Sample Failures (up to 20)

- `v2-001` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Venus.`
- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `glucose. Plants take in glucose during photosynthesis.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Mediterranean Sea lies between Africa and Australia.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the liver.`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Jupiter and Saturn.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Nairobi.`
- `v2-010` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Sahara Desert contains the Sahara Desert.`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star in our solar system is the Milky Way.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The element with atomic number 6 has the atomic number 6.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by Raymond Briggs.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `100°C.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The hemoglobin is the oxygen-producing unit of the blood cells.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty was gifted the Statue of Liberty to the United States.`
- `v2-017` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `magnetic.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The atmospheric pressure is the pressure that rises above the atmospheric level.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the hip.`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en büyük akarsu gölü olan Kocaeli'dir. Türkiye'nin en büyük gölesidir.`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Marmara"]}` | reply: `İstanbul Boğazı, Karadeniz'e dökülen Karadeniz'in en büyük akarsu yatağından oluşur. Karadeniz'in en derin noktası olan Boğaz, Karadeniz'in `
- `v2-024` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en yüksek dağı, Türkiye'nin en yüksek dağlarından biri olan Kocaeli'dir.`
