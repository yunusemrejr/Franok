# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-logic-r3b/model.q4` (version `None`, format `q4`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 67/200 (33.5%)
- **Speed**: 137.42 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=22 (11.0%), repetition_loop=28 (14.0%), wrong_lang=0 (0.0%)
- **False tool triggers**: 0/188 (0.0%) | non-tool=0/176 (0.0%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: none

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 5 | 25.0% | 0 | 0 | 0 | 0 |
| creative_writing | 16/16 | 7 | 43.8% | 0 | 3 | 3 | 0 |
| factual_qa | 24/24 | 4 | 16.7% | 0 | 0 | 2 | 0 |
| logic_algebra | 16/16 | 1 | 6.2% | 0 | 0 | 2 | 0 |
| logic_calculus | 14/14 | 2 | 14.3% | 0 | 4 | 3 | 0 |
| logic_cs | 16/16 | 4 | 25.0% | 0 | 0 | 1 | 0 |
| logic_puzzles | 16/16 | 4 | 25.0% | 0 | 3 | 10 | 0 |
| logic_trivia | 14/14 | 1 | 7.1% | 0 | 0 | 0 | 0 |
| question_understanding | 24/24 | 6 | 25.0% | 0 | 3 | 3 | 0 |
| style_pairs | 16/16 | 9 | 56.2% | 0 | 8 | 2 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 1 | 2 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 57 | 33.9% | 0 |
| tr | 32/32 | 10 | 31.2% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 7 | 43.8% |
| both | 92/92 | 39 | 42.4% |
| logic | 92/92 | 21 | 22.8% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 0/176 (0.0%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.1695
- Word count: ELI5=70.5 vs Technical=112.75
- Avg word len: ELI5=4.489 vs Technical=4.941 (technical longer: 100.0%)
- Avg sentence len: ELI5=16.172 vs Technical=19.984

## Sample Failures (up to 20)

- `v2-001` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Venus has the Great Red Spot.`
- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `glucose. Plants take glucose in their photosynthesis.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Mediterranean Sea lies between Africa and Australia.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the mouth. The largest organ of the human body, the mouth is the liver, is the duodenum, and is the l`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `James Watt.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Kikuyu.`
- `v2-010` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Sahara Desert is located in the Arabian Sea.`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star to Earth is the Milky Way.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The atomic number 6 has atomic number 6.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by Oscar Wilde.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `100 degrees Celsius. Freezing Points To freeze a liquid at its freezing point, the freezing point of pure water must be at the point of free`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Hemoglobin contains two molecules, called hemoglobin molecules, that carry oxygen to the liver.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty was gifted the Statue of Liberty to the United States.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The atmospheric pressure is the pressure that pushes the ground upward on a surface.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the pelvis, which is made up of more than 10,000 bones.`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en derin noktası olan Kocaeli'dir.`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Marmara"]}` | reply: `İstanbul Boğazı, Türkiye'nin Karadeniz Bölgesi'nde yer alan iki büyük boğazdır. Boğazın en dar noktası, İstanbul Boğazı'nın en dar noktası o`
- `v2-023` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Cumhuriyet, Türkiye Cumhuriyeti'nin 1939 yılında ilan edilmesinden sonra ilan edildi.`
- `v2-024` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en yüksek dağı, Türkiye'nin toplam yüksekliği 1000 metreyi geçen Kocaeli'dir.`
