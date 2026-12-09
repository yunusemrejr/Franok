# Franok V2 Evaluation Summary

- **Model**: `work/v8/exports/model.q4` (version `0.8.0`, format `q4`, params `54106292`)
- **Items**: 200 total, 200 deterministically graded | **Pass rate**: 47/200 (23.5%)
- **Speed**: 61.07 tok/s | **Temperature**: 0 | **Max tokens**: 160
- **Diagnostics**: empty=0 (0.0%), truncated=78 (39.0%), repetition_loop=78 (39.0%), wrong_lang=0 (0.0%)
- **False tool triggers**: 17/188 (9.0%) | non-tool=17/176 (9.7%), negative-tool=0/12 (0.0%)
  - Breakdown by tool: compute=9, convert=4, design=4

## By Category

| Category | Graded | Passed | Pass Rate | Empty | Trunc | Loop | Wrong Lang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_gen | 20/20 | 0 | 0.0% | 0 | 3 | 1 | 0 |
| creative_writing | 16/16 | 4 | 25.0% | 0 | 9 | 10 | 0 |
| factual_qa | 24/24 | 1 | 4.2% | 0 | 9 | 7 | 0 |
| logic_algebra | 16/16 | 0 | 0.0% | 0 | 6 | 7 | 0 |
| logic_calculus | 14/14 | 2 | 14.3% | 0 | 9 | 9 | 0 |
| logic_cs | 16/16 | 2 | 12.5% | 0 | 9 | 7 | 0 |
| logic_puzzles | 16/16 | 3 | 18.8% | 0 | 2 | 5 | 0 |
| logic_trivia | 14/14 | 0 | 0.0% | 0 | 5 | 8 | 0 |
| question_understanding | 24/24 | 3 | 12.5% | 0 | 10 | 10 | 0 |
| style_pairs | 16/16 | 9 | 56.2% | 0 | 10 | 8 | 0 |
| tool_decision | 24/24 | 23 | 95.8% | 0 | 6 | 6 | 0 |

## By Language

| Lang | Graded | Passed | Pass Rate | Wrong Lang |
| --- | ---: | ---: | ---: | ---: |
| en | 168/168 | 40 | 23.8% | 0 |
| tr | 32/32 | 7 | 21.9% | 0 |

## By Variant Focus

| Variant Focus | Graded | Passed | Pass Rate |
| --- | ---: | ---: | ---: |
| base | 16/16 | 4 | 25.0% |
| both | 92/92 | 27 | 29.3% |
| logic | 92/92 | 16 | 17.4% |

## Tool Metrics

- Positive route accuracy: 12/12 (100.0%)
- Positive end-to-end (route + parse): 11/12 (91.7%)
- Negative false-trigger rate: 0/12 (0.0%)
- Non-tool categories false-trigger rate: 17/176 (9.7%)
- Micro P/R/F1: 1.000 / 1.000 / 1.000 | Macro F1: 1.0

## Style Pairs (ELI5 vs Technical)

- Complete pairs: 8 | Mean Jaccard: 0.1776
- Word count: ELI5=104.125 vs Technical=63.375
- Avg word len: ELI5=4.65 vs Technical=4.89 (technical longer: 50.0%)
- Avg sentence len: ELI5=15.082 vs Technical=11.229

## Sample Failures (up to 20)

- `v2-002` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Plants take in photosynthesis as a byproduct.`
- `v2-003` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The chemical symbol for gold is gold.`
- `v2-004` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Ocean Ocean lies between Africa and Australia, specifically in the Atlantic Ocean. The Atlantic Ocean is the second largest ocean on Ear`
- `v2-005` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The largest organ of the human body is the human heart. The heart is the largest organ of the human body, responsible for blood and oxygenat`
- `v2-006` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Biogeogogy`
- `v2-007` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The capital of New Zealand is Tokyo. It is the largest city in the world and the largest hotel in the world.`
- `v2-008` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Human DNA is stored in cells. Human DNA is the most common and widely used form of information. Human cells are the building blocks of all l`
- `v2-009` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The SI unit of electric current is the vacuum current. It is a material that is used to convert heat into mechanical energy. The SI unit is `
- `v2-010` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The Sahara is the largest continent in the world. It covers about 9.2 million square kilometers and is the second largest continent on Earth`
- `v2-011` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The closest star to Earth is Jupiter. The star is located in the center of the Solar System, approximately one-half of the planet's diameter`
- `v2-012` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `6 is also a positive atomic number.`
- `v2-013` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Hamlet is a play in the 1930s. It's a classic story about a young girl named Hamlet who is a brave and kind girl who loves to explore the wo`
- `v2-014` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The freezing point of pure water in degrees Celsius at standard atmospheric pressure is approximately 300 degrees Celsius. This is the stand`
- `v2-015` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Hemoglobin is a blood cell-derived protein that serves as a transport molecule to the cells of the body. Hemoglobin is essential for the tra`
- `v2-016` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The United States gifted Liberty to the United States by the 1960s. Liberty was a symbol of freedom and liberty, and it was a symbol of the `
- `v2-017` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The force that keeps planets in orbit around the Sun is the force that keeps them in orbit. The force that keeps planets moving is the same `
- `v2-018` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The instrument measures atmospheric pressure.`
- `v2-019` (factual_qa/en, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `The longest bone in the adult human body is the osteoclinium. The osteoclinium is the largest bone in the human body and is located in the b`
- `v2-020` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye Büyük Millet Meclisi, İstanbul'un Fatih ilçesinde, Fatih ilçesinin 14. ve 15. km kuzeyindeki Eminönü'nde kuruldu.`
- `v2-021` (factual_qa/tr, `regex_any`): detail=`{"reason": "no pattern matched"}` | reply: `Türkiye'nin en büyük gölü Pasifik Okyanusu'dur.`
