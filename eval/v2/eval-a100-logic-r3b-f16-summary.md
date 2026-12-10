# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-logic-r3b/model.f16` (version `None`, format `f16`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 71/200 (35.5%)
- **Speed**: 65.55 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=27 (13.5%), repetition_loop=40 (20.0%), wrong_lang=0 (0.0%)
- **False tool triggers**: 0/188 (0.0%) | non-tool=0/176 (0.0%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: none

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 7 | 35.0% | 0 | 1 | 0 | 0 |
| creative_writing | 16/16 | 6 | 37.5% | 0 | 2 | 5 | 0 |
| factual_qa | 24/24 | 5 | 20.8% | 0 | 0 | 2 | 0 |
| logic_algebra | 16/16 | 2 | 12.5% | 0 | 2 | 3 | 0 |
| logic_calculus | 14/14 | 3 | 21.4% | 0 | 5 | 6 | 0 |
| logic_cs | 16/16 | 5 | 31.2% | 0 | 1 | 4 | 0 |
| logic_puzzles | 16/16 | 2 | 12.5% | 0 | 6 | 11 | 0 |
| logic_trivia | 14/14 | 1 | 7.1% | 0 | 0 | 0 | 0 |
| question_understanding | 24/24 | 8 | 33.3% | 0 | 2 | 3 | 0 |
| style_pairs | 16/16 | 8 | 50.0% | 0 | 7 | 5 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 1 | 1 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 61 | 36.3% | 0 |
| tr | 32/32 | 10 | 31.2% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 6 | 37.5% |
| both | 92/92 | 44 | 47.8% |
| logic | 92/92 | 21 | 22.8% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 0/176 (0.0%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.1803
- Word count: ELI5=79.75 vs Technical=116.125
- Avg word len: ELI5=4.327 vs Technical=4.872 (technical longer: 87.5%)
- Avg sentence len: ELI5=17.735 vs Technical=23.204

## Sample Failures (up to 20)

- `v2-001` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Venus has the Great Red Spot.`
- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `glucose. Plants take glucose in their photosynthesis.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Mediterranean Sea lies between Africa and Australia.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the mouth. The largest organ of the human body, the mouth is the largest organ of the body, and it is`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `James Earl Ray.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Fukushima.`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star to Earth is the Milky Way.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The element has atomic number 6.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by Iain Kelsey.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `100 degrees Celsius at standard atmospheric pressure.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Hemoglobin contains the protein hemoglobin that is responsible for carrying oxygen to the muscles and brain.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty was gifted the Statue of Liberty to the United States.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The atmospheric pressure is measured by using the metric system's metric system. The atmospheric pressure is the pressure that is pushed by `
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the pelvis, which is made up of more than 10,000 bones.`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en derin noktası olan Kocaeli'dir. Türkiye'nin en yüksek noktası 1000 metreyi aşan yükseklikteki Koca`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Marmara"]}` | reply: `İstanbul Boğazı, Türkiye'nin Karadeniz Bölgesi'nde yer alan iki büyük boğazdır. Bu iki boğazın en uzunluğu 1.500 km'dir. Boğazın en dar nokt`
- `v2-023` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Cumhuriyet, Türkiye Cumhuriyeti'nin kuruluş yılını 1 Ocak 1921 olarak belirlemiştir.`
- `v2-024` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en yüksek dağı, Türkiye'nin toplam yüzey alanı 11.900.000 metrekaredir.`
- `v2-026` (question_understanding/en, `regex_all`): detail=`{"missing": ["\\b(host|non-?living|not living|inside\\b|cannot reproduce|can't reproduce|acellular|capsid)\\b", "\\b(living|single-?cell\\w*|unicellular|independent\\w*|antibiotic|prokaryot\\w*|cells?\\b)\\b"]}` | reply: `viruses differ from bacteria by producing a protein called a phospholipid. Viruses are made up of phospholipids, which are a type of lipid.`
