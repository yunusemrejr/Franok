# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-ctrl-zero/model.q4` (version `None`, format `q4`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 53/200 (26.5%)
- **Speed**: 124.02 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=21 (10.5%), repetition_loop=50 (25.0%), wrong_lang=0 (0.0%)
- **False tool triggers**: 2/188 (1.1%) | non-tool=2/176 (1.1%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: design=2

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 3 | 15.0% | 0 | 0 | 2 | 0 |
| creative_writing | 16/16 | 6 | 37.5% | 0 | 2 | 6 | 0 |
| factual_qa | 24/24 | 2 | 8.3% | 0 | 1 | 3 | 0 |
| logic_algebra | 16/16 | 2 | 12.5% | 0 | 0 | 3 | 0 |
| logic_calculus | 14/14 | 2 | 14.3% | 0 | 4 | 8 | 0 |
| logic_cs | 16/16 | 2 | 12.5% | 0 | 1 | 3 | 0 |
| logic_puzzles | 16/16 | 3 | 18.8% | 0 | 3 | 4 | 0 |
| logic_trivia | 14/14 | 1 | 7.1% | 0 | 0 | 0 | 0 |
| question_understanding | 24/24 | 5 | 20.8% | 0 | 3 | 8 | 0 |
| style_pairs | 16/16 | 3 | 18.8% | 0 | 7 | 9 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 0 | 4 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 44 | 26.2% | 0 |
| tr | 32/32 | 9 | 28.1% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 6 | 37.5% |
| both | 92/92 | 34 | 37.0% |
| logic | 92/92 | 13 | 14.1% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 2/176 (1.1%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.2414
- Word count: ELI5=82.875 vs Technical=121.25
- Avg word len: ELI5=4.664 vs Technical=4.765 (technical longer: 75.0%)
- Avg sentence len: ELI5=18.329 vs Technical=21.063

## Sample Failures (up to 20)

- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `glucose.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Atlantic Ocean lies between Africa and Australia.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the pelvis.`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `James Earl Ray.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Nelson, which is located in the state of New Zealand.`
- `v2-008` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The most human DNA stored is the mitochondrial DNA.`
- `v2-010` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Sahara Desert is located in the Sahara Desert.`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star to Earth is called a star.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The atomic number 6 is the smallest element in the set of all elements.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by John Steinbeck.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The freezing point of pure water in degrees Celsius at standard atmospheric pressure is approximately 1.5 degrees Celsius.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The hemoglobin is the oxygen-producing hemoglobin.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty to the United States is Canada.`
- `v2-017` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `heat.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Air pressure is the pressure of atmospheric pressure.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the skeletal bone.`
- `v2-020` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye Büyük Millet Meclisi, Türkiye Büyük Millet Meclisi'nin 19. ve 20. dönemlerinde, 1950'den 1960'a kadar, 1961'den 1970'e kadar, 1971'd`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en büyük göllerinden biri olan ve Türkiye'nin en büyük doğal gölü olan, Türkiye'nin en çok yağış alan`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Marmara"]}` | reply: `İstanbul Boğazı, İstanbul Boğazı'nın en büyük iki denizi arasında yer alır. İstanbul Boğazı, Türkiye'nin Karadeniz Bölgesi'nin doğusunda, Ka`
