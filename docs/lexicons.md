# Franok-1 dictionary data

The two local dictionaries are independent adaptations with separate licenses. Franok’s MIT license covers the lookup code. The entries retain the licenses below. No dictionary entries were used to train the original model.

## English

[Open English Wordnet 2025+](https://en-word.net/downloads) by the Open English Wordnet Team, derived from Princeton University WordNet. Copyright 2019–present, The Open English Wordnet Team. Adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 2025+ release includes proper names from Open English Namenet. The original [license notice](https://github.com/globalwordnet/english-wordnet/blob/dc343f2683279ecbb13fab4e2fd778d7b162d287/WNDB_License.txt) appears below.

This software and database is being provided to you, the LICENSEE, by the Open English Wordnet team under the Creative Commons Attribution 4.0 International License (CC-BY 4.0).

Open English Wordnet 2023 Copyright 2023 by the Open English Wordnet team.

Permission to use, copy, modify and distribute this software and database and its documentation for any purpose and without fee or royalty is hereby granted, provided that you agree to comply with the following copyright notice and statements, including the disclaimer, and that the same appear on ALL copies of the software, database and documentation, including modifications that you make for internal use or for distribution.

WordNet 3.1 Copyright 2011 by Princeton University. All rights reserved.

THIS SOFTWARE AND DATABASE IS PROVIDED "AS IS" AND PRINCETON UNIVERSITY MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR IMPLIED. BY WAY OF EXAMPLE, BUT NOT LIMITATION, PRINCETON UNIVERSITY MAKES NO REPRESENTATIONS OR WARRANTIES OF MERCHANT- ABILITY OR FITNESS FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF THE LICENSED SOFTWARE, DATABASE OR DOCUMENTATION WILL NOT INFRINGE ANY THIRD PARTY PATENTS, COPYRIGHTS, TRADEMARKS OR OTHER RIGHTS.

The name of Princeton University or Princeton may not be used in advertising or publicity pertaining to distribution of the software and/or database. Title to copyright in this software, database and any associated documentation shall at all times remain with Princeton University and LICENSEE agrees to preserve same.

## Turkish

[Turkish WordNet KeNet](https://github.com/StarlangSoftware/TurkishWordNet/tree/89fee78195cac782010655cf1d04bae800c83fa5) by O. Bakay, O. Ergelen, E. Sarmis, S. Yildirim, A. Kocabalcioglu, B. N. Arican, M. Ozcelik, E. Saniyar, O. Kuyrukcu, B. Avar and O. T. Yıldız, GWC 2021. The source is StarlangSoftware’s native turkish_wordnet.xml lexical data. The [data license](https://github.com/StarlangSoftware/TurkishWordNet/blob/89fee78195cac782010655cf1d04bae800c83fa5/README.md) and the license for the adapted Turkish dictionary and its membership index are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Processing

The builder verifies source hashes, selects headwords and definitions, normalizes spacing and lookup case, groups senses, keeps up to eight senses and four related lemmas per entry and omits examples, long entries and relations. It writes each language to its own sorted gzip file with a separate Bloom filter. A positive filter result always requires an exact match. The UI shows up to three senses, or the first available sense of each word for a comparison. Glosses can be dated, incomplete or inappropriate for a particular context. Dictionary content does not imply endorsement by the original authors.

Rebuild the data from the repository root with Python 3.12. Binary compression can vary across zlib versions. Keep the generated manifest and archives together.

```sh
mkdir -p work/lexicon
curl -fLsS https://en-word.net/downloads/english-wordnet-2025-plus.xml.gz -o work/lexicon/en.xml.gz
curl -fLsS https://raw.githubusercontent.com/StarlangSoftware/TurkishWordNet/89fee78195cac782010655cf1d04bae800c83fa5/src/main/resources/turkish_wordnet.xml -o work/lexicon/kenet.xml
python tools/build_lexicon.py work/lexicon
node eval/franok1/lexicon.mjs
```
