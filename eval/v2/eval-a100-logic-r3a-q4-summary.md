# Franok V2 Evaluation Summary

- **Model**: `work/v2/exports/a100-logic-r3a/model.q4` (version `None`, format `q4`, params `49179685`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 55/200 (27.5%)
- **Speed**: 146.9 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=25 (12.5%), repetition_loop=44 (22.0%), wrong_lang=0 (0.0%)
- **False tool triggers**: 1/188 (0.5%) | non-tool=1/176 (0.6%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: design=1

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 0 | 0.0% | 0 | 0 | 0 | 0 |
| creative_writing | 16/16 | 8 | 50.0% | 0 | 4 | 3 | 0 |
| factual_qa | 24/24 | 2 | 8.3% | 0 | 0 | 3 | 0 |
| logic_algebra | 16/16 | 1 | 6.2% | 0 | 2 | 1 | 0 |
| logic_calculus | 14/14 | 4 | 28.6% | 0 | 4 | 7 | 0 |
| logic_cs | 16/16 | 3 | 18.8% | 0 | 2 | 5 | 0 |
| logic_puzzles | 16/16 | 3 | 18.8% | 0 | 0 | 8 | 0 |
| logic_trivia | 14/14 | 0 | 0.0% | 0 | 0 | 1 | 0 |
| question_understanding | 24/24 | 6 | 25.0% | 0 | 4 | 5 | 0 |
| style_pairs | 16/16 | 5 | 31.2% | 0 | 9 | 6 | 0 |
| tool_decision | 24/24 | 23 | 95.8% | 0 | 0 | 5 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 46 | 27.4% | 0 |
| tr | 32/32 | 9 | 28.1% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 8 | 50.0% |
| both | 92/92 | 31 | 33.7% |
| logic | 92/92 | 16 | 17.4% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 11/12 (91.7%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 1/176 (0.6%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.1424
- Word count: ELI5=71.5 vs Technical=119.25
- Avg word len: ELI5=4.704 vs Technical=4.823 (technical longer: 62.5%)
- Avg sentence len: ELI5=16.788 vs Technical=25.629

## Sample Failures (up to 20)

- `v2-001` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Venus has the Great Red Spot, a planet that has the Great Red Spot.`
- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Plants take in photosynthesis during photosynthesis.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The ocean between Africa and Australia is the Atlantic Ocean.`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the pancreas.`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `James Clerk Maxwell.`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Fiji.`
- `v2-008` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The mitochondria.`
- `v2-010` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Sahara Desert contains the Sahara Desert, a continental region.`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star to Earth is Mercury.`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The element with atomic number 6 has the element atomic number 6.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The play *Hamlet* was written by Alan Jay Lerner.`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The freezing point of water at standard atmospheric pressure is approximately $\boxed{\frac{\pi}{2} C}$.`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Blood vessels. Blood vessels are the blood cells that carry oxygen to the blood.`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Statue of Liberty was gifted the Statue of Liberty to the United States.`
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Application pressure.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the pelvis.`
- `v2-020` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye Büyük Millet Meclisi, Türkiye'nin en büyük siyasi partisi ve Türkiye'nin ilk büyük siyasi partisi olarak kabul edilir. Türkiye Büyük`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü, Türkiye'nin en büyük akarsu gölüdür. Türkiye'nin en büyük diplerinde bulunan ve en çok su alan göller arasında en`
- `v2-022` (factual_qa/tr, `regex_all`): detail=`{"missing": ["Karadeniz", "Marmara"]}` | reply: `İstanbul Boğazı, Boğaziçi'nin iki farklı bölümünü birbirine bağlayan Boğaziçi Köprüsü'nün en uzunluğu 1.500 metre olan Boğaziçi'nin en uzun `
