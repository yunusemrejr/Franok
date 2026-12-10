# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-ctrl/model.q4` (version `None`, format `q4`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 57/200 (28.5%)
- **Speed**: 85.26 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=20 (10.0%), repetition_loop=53 (26.5%), wrong_lang=0 (0.0%)
- **False tool triggers**: 2/188 (1.1%) | non-tool=2/176 (1.1%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: design=2

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 2 | 10.0% | 0 | 1 | 3 | 0 |
| creative_writing | 16/16 | 5 | 31.2% | 0 | 3 | 9 | 0 |
| factual_qa | 24/24 | 3 | 12.5% | 0 | 0 | 4 | 0 |
| logic_algebra | 16/16 | 2 | 12.5% | 0 | 1 | 2 | 0 |
| logic_calculus | 14/14 | 4 | 28.6% | 0 | 2 | 6 | 0 |
| logic_cs | 16/16 | 3 | 18.8% | 0 | 0 | 3 | 0 |
| logic_puzzles | 16/16 | 4 | 25.0% | 0 | 3 | 6 | 0 |
| logic_trivia | 14/14 | 0 | 0.0% | 0 | 0 | 0 | 0 |
| question_understanding | 24/24 | 4 | 16.7% | 0 | 0 | 8 | 0 |
| style_pairs | 16/16 | 6 | 37.5% | 0 | 7 | 9 | 0 |
| tool_decision | 24/24 | 24 | 100.0% | 0 | 3 | 3 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 50 | 29.8% | 0 |
| tr | 32/32 | 7 | 21.9% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 5 | 31.2% |
| both | 92/92 | 33 | 35.9% |
| logic | 92/92 | 19 | 20.6% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 12/12 (100.0%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 2/176 (1.1%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.3075
- Word count: ELI5=70.625 vs Technical=113.875
- Avg word len: ELI5=4.671 vs Technical=4.907 (technical longer: 87.5%)
- Avg sentence len: ELI5=19.796 vs Technical=21.065

## Sample Failures (up to 20)

- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `oxygen.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The ocean between Africa and Australia is the Pacific Ocean.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the pancreas.`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `James Eliot.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is the city of Cookingham.`
- `v2-008` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The most human DNA stored is the mitochondrial DNA.`
- `v2-010` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Sahara Desert contains the Sahara Desert.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The atomic number 6 is the smallest element in the set of all elements.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by John Steinbeck.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The freezing point of pure water in degrees Celsius at standard atmospheric pressure is about 100 degrees Celsius.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The hemoglobin is the oxygen-rich blood cell that carries oxygen to cells.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty to the United States is given the title of "Liberty of the United States."`
- `v2-017` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `heat.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The pressure of atmospheric pressure is calculated using the formula: pressure = (pressure of atmospheric water) / (pressure of air) The pre`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the skeletal bone.`
- `v2-020` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye Büyük Millet Meclisi, 1920'de İstanbul'da kurulan ve 1924'te Türkiye Büyük Millet Meclisi'ne seçilen ve 1928'de Türkiye Büyük Millet`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en büyük göllerinden biri olan ve Türkiye'nin en büyük doğal gölü olan, Türkiye'nin güneydoğu köşesin`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Marmara"]}` | reply: `İstanbul Boğazı, Türkiye'nin Karadeniz Bölgesi'nde yer alan bir boğazdır. Karadeniz'in Karadeniz kıyıları, Karadeniz'den sonra Türkiye'nin e`
- `v2-023` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Cumhuriyet, 1920'de ilan edilen ve 1930'da yürürlüğe giren bir kanunla tanımlanan bir devlet kurumudur. Cumhuriyet, 1921'de yürürlüğe giren `
