# Training: the Rust trainer compared with pycrfsuite

The `train` feature trains with `crfs` 0.4.1 (optimizer: `liblbfgs` 0.1.0, a Rust port of libLBFGS). Upstream trains
with CRFsuite through python-crfsuite 0.9.12. This file measures how far apart the two are. The shipped models are not
affected: they are upstream's, unchanged.

The tables are written by `uv run python train_report.py` (in `parity/`). Both trainers get the same rows in the same
order (parserator's rows, exact duplicates dropped, first-seen order), the same features and `c1 = 0.1`, `c2 = 0.01`,
`minfreq = 0`. "Strings" are the golden inputs of `goldens/goldens.jsonl.gz` that have at least one token.

## Summary

Of the 5,427 golden strings, for the generic / person / company models:

- **Rust against pycrfsuite, same rows and order:** 19 / 30 / 6 strings are labelled differently (99.65% / 99.45% /
  99.89% identical).
- **That is more than training order alone causes.** pycrfsuite runs on shuffled rows differ among themselves on 7.0 /
  15.4 / 2.8 strings on average (at most 11 / 21 / 5). So the Rust models are further from a pycrfsuite model than
  another pycrfsuite run usually is: roughly two to three times for generic, and 1.5 to 2 times for person and company.
- **Against the shipped models** the Rust models differ on 22 / 27 / 6 strings, pycrfsuite's retrained ones on 5 / 17 /
  2.
- **Accuracy:** no difference that the data can show. In 5-fold cross-validation the two trainers are within 4 tokens
  and 2 strings of each other for every model.
- **The disagreements are on uncertain strings.** On every one, pycrfsuite gives its own winning labelling a
  probability below 0.6 (median 0.35 to 0.48, against about 0.98 over all strings), and 31% to 50% of them are also
  strings on which the shuffled pycrfsuite runs disagree with each other.
- **Speed:** the Rust trainer took 1,261 / 508 / 85 seconds against CRFsuite's 42 / 10 / 8 (16-core machine; the three
  Rust runs ran side by side, each on one core).

**Why they differ.** Shown by these runs: both trainers generate the same number of features and report the same
objective after the first step, then take different paths (section 2), and they stop at different points short of the
optimum. When both are run longer (Rust 2,000 steps, CRFsuite 3,000 with its `delta` test off) the objectives come
within 0.06 of each other and the disagreements drop to 5 / 19 / 1 strings. Suspected but not shown: that the rest,
mostly in the person model, is also unfinished optimization; neither long run had converged when it hit its limit. The
path differences are put down to the optimizer differences below, found by reading the source; their separate effects
were not measured.

## How crfs training differs from CRFsuite training

Found by reading `crfs` 0.4.1 and `liblbfgs` 0.1.0 against the CRFsuite and libLBFGS sources in the python-crfsuite
0.9.12 source distribution.

The same in both: which features are generated (observed state and transition features, frequency at least `minfreq`,
no `possible_states` or `possible_transitions`), the L2 term, OWL-QN when `c1 > 0`, 6 memories, `epsilon` 1e-5, at most
20 line-search trials, pruning of zero weights, and the model file format.

Different:

| # | CRFsuite | crfs 0.4.1 / liblbfgs 0.1.0 |
|---|---|---|
| 1 | Stops when the objective improved by less than `delta` = 1e-5 (relative) over the last `period` = 10 iterations. This is what ends every run here. | The test is commented out in `liblbfgs`; `period` and `delta` are accepted and ignored. Only the gradient test (`epsilon`) and the iteration limit remain. |
| 2 | Iteration limit: unlimited by default. | This crate stops at 1,000 when none is given (`train::DEFAULT_MAX_ITERATIONS`), because of 1. |
| 3 | After the first iteration the line search starts with a step of 1. | Starts with a step of at most unit length: `min(1, \|d\|) / \|d\|`. |
| 4 | OWL-QN sufficient decrease is measured against the pseudo-gradient times the change actually made (after projection onto the orthant). | Measured against `step` times the pseudo-gradient dot the search direction. |
| 5 | A line search that fails ends training and keeps the last accepted weights. | After 20 trials the last trial point is accepted. A line-search error is printed to standard output and training goes on. |
| 6 | `max_iterations = N` takes N steps. | The optimizer counts a first pass that does not move; this crate asks for one more, so N means N steps. |
| 7 | Forward-backward with scaling factors. | Forward-backward in log space, and every row costs time proportional to the total number of features, which makes it far slower. |

Row 5 is read from the source; no line-search error was seen in these runs.

<!-- generated: start -->

## 1. Same rows, same order

Golden strings with at least one token, tagged by each model. "Rows" is used/read. Weight counts are Rust / pycrfsuite / in both; a weight missing from one model counts as 0 in the difference. The last column compares the Rust library with pycrfsuite's tagger on the Rust-trained model (strings without a newline).

| model | rows | strings identical | tokens identical | Rust vs shipped: strings differ | pycrfsuite vs shipped: strings differ | weights | abs. difference max / median | training time Rust / CRFsuite | same labels, Rust engine |
|---|---|---|---|---|---|---|---|---|---|
| generic | 3,018/4,281 | 99.65% (5,408/5,427) | 99.77% (15,856/15,892) | 22/5,427 (0.41%) | 5/5,427 (0.09%) | 8,973 / 8,818 / 8,693 | 1.456 / 0.0105 | 1261 s / 42 s | 4,317/4,317 |
| person | 2,252/2,898 | 99.45% (5,397/5,427) | 99.73% (15,849/15,892) | 27/5,427 (0.50%) | 17/5,427 (0.31%) | 3,915 / 3,976 / 3,878 | 0.404 / 0.0067 | 508 s / 10 s | 4,317/4,317 |
| company | 766/1,383 | 99.89% (5,421/5,427) | 99.95% (15,884/15,892) | 6/5,427 (0.11%) | 2/5,427 (0.04%) | 3,817 / 3,874 / 3,780 | 0.332 / 0.0059 | 85 s / 8 s | 4,317/4,317 |


Disagreeing strings, Rust vs pycrfsuite: 55 in total, all listed. A string that two models get differently appears once for each. P columns are pycrfsuite's probability of its own labelling and of the Rust labelling.

| model | string | token: Rust / pycrfsuite | P(own) | P(Rust's) |
|---|---|---|---|---|
| generic | `"MIRANDA\n  "` | `"MIRANDA"` Surname / GivenName | 0.498 | 0.495 |
| generic | `"JR EWING"` | `"JR"` SuffixGenerational / GivenName | 0.393 | 0.367 |
| generic | `"Jane Doe, Personal Representative"` | `"Jane"` GivenName / CorporationName, `"Doe,"` Surname / CorporationName | 0.440 | 0.380 |
| generic | `"Acme LLC, an Ohio limited liability company"` | `"an"` CorporationName / CorporationLegalType | 0.308 | 0.281 |
| generic | `"François Müller"` | `"François"` CorporationName / GivenName, `"Müller"` CorporationName / Surname | 0.518 | 0.475 |
| generic | `"John Smith / Jane Smith"` | `"Smith"` Surname / MiddleName, `"/"` SuffixGenerational / CorporationNameBranchIdentifier | 0.320 | 0.249 |
| generic | `"John Smith/Jane Smith"` | `"Smith"` Surname / MiddleName, `"/"` SuffixGenerational / CorporationNameBranchIdentifier | 0.320 | 0.249 |
| generic | `"#1 Smith"` | `"#"` CorporationNameBranchIdentifier / CorporationName, `"1"` CorporationNameBranchIdentifier / CorporationName, `"Smith"` Surname / CorporationName | 0.477 | 0.421 |
| generic | `"II"` | `"II"` SuffixGenerational / Surname | 0.399 | 0.301 |
| generic | `"123456789"` | `"123456789"` CorporationNameBranchIdentifier / CorporationName | 0.474 | 0.420 |
| generic | `"Wilt \"Wilt the Stilt\" Chamberlain"` | `"Stilt\""` Nickname / CorporationName, `"Chamberlain"` Surname / CorporationName | 0.389 | 0.288 |
| generic | `"CANDYALITY III"` | `"CANDYALITY"` CorporationName / CorporationNameOrganization, `"III"` CorporationName / SuffixGenerational | 0.320 | 0.310 |
| generic | `"Moore&Beal Inc"` | `"&"` CorporationName / CorporationNameAndCompany, `"Beal"` CorporationName / CorporationNameAndCompany | 0.562 | 0.419 |
| generic | `"GEORGE MANDO & FOUAD MANDO"` | `"GEORGE"` GivenName / CorporationName, `"MANDO"` Surname / CorporationName, `"&"` And / CorporationName, `"FOUAD"` GivenName / CorporationName, `"MANDO"` Surname / CorporationName | 0.493 | 0.466 |
| generic | `"P.H. OF BERKSHIRE CENTER"` | `"P.H."` CorporationName / CorporationNameOrganization | 0.345 | 0.322 |
| generic | `"Capt. A.H. Mitchell\"\nTherese G Franzen\""` | `"Therese"` GivenName / CorporationName, `"G"` MiddleInitial / CorporationName, `"Franzen\""` Surname / CorporationName | 0.218 | 0.117 |
| generic | `"Mary Lou Soffa"` | `"Lou"` GivenName / MiddleName | 0.508 | 0.483 |
| generic | `"MIAN RIAZ AHMAD"` | `"RIAZ"` Surname / MiddleName | 0.294 | 0.271 |
| generic | `"ELIZABETH VETRERO KOTZÉ"` | `"ELIZABETH"` CorporationName / GivenName, `"VETRERO"` CorporationName / MiddleName, `"KOTZÉ"` CorporationName / Surname | 0.447 | 0.415 |
| person | `"ROMAN\n  "` | `"ROMAN"` GivenName / Surname | 0.501 | 0.499 |
| person | `"GARRETT\n  "` | `"GARRETT"` Surname / GivenName | 0.500 | 0.500 |
| person | `"swidler spanola & co, llc"` | `"swidler"` GivenName / Surname, `"spanola"` MiddleName / GivenName | 0.248 | 0.228 |
| person | `"source one restaurant corporation"` | `"one"` Surname / MiddleName, `"restaurant"` GivenName / MiddleName | 0.252 | 0.229 |
| person | `"petropoulos washer service"` | `"petropoulos"` GivenName / Surname, `"washer"` MiddleName / GivenName | 0.476 | 0.456 |
| person | `"gordon & glickson llc"` | `"llc"` SuffixOther / Surname | 0.447 | 0.416 |
| person | `"great dane limited partnership"` | `"great"` GivenName / PrefixOther | 0.357 | 0.351 |
| person | `"carpenters local # 790 pac"` | `"local"` Surname / MiddleName | 0.137 | 0.127 |
| person | `"carpenters local 636"` | `"local"` Surname / MiddleName, `"636"` SuffixOther / Surname | 0.291 | 0.253 |
| person | `"illilnois medical anesthesia politicval action comm."` | `"anesthesia"` Surname / MiddleName, `"politicval"` SuffixOther / Surname | 0.140 | 0.132 |
| person | `"BAFCO\n  "` | `"BAFCO"` Surname / GivenName | 0.508 | 0.491 |
| person | `"circle bar n ranch"` | `"bar"` GivenName / SuffixGenerational | 0.344 | 0.309 |
| person | `"eye see 360"` | `"360"` And / SuffixOther | 0.376 | 0.354 |
| person | `"usg (opic)"` | `"(opic)"` Surname / Nickname | 0.501 | 0.488 |
| person | `"local union no.9 ibew political committee"` | `"no.9"` And / MiddleName | 0.362 | 0.346 |
| person | `"int'l brotherhood of electrical workers local 34"` | `"34"` And / SuffixOther | 0.078 | 0.073 |
| person | `"teamsters local 916 drive fund"` | `"local"` Surname / MiddleName | 0.478 | 0.426 |
| person | `"administrative dist council 1 int'l union of bricklayer & allied craft"` | `"int'l"` Nickname / GivenName, `"union"` GivenName / Surname, `"of"` MiddleName / SuffixOther | 0.066 | 0.060 |
| person | `"sons of the american legion post # 300"` | `"#"` SuffixGenerational / MiddleInitial, `"300"` And / Surname | 0.115 | 0.110 |
| person | `"BEST PRACTICE HS"` | `"PRACTICE"` MiddleName / Surname, `"HS"` Surname / SuffixOther | 0.342 | 0.340 |
| person | `"Dentistry 2000"` | `"Dentistry"` Surname / GivenName, `"2000"` And / MiddleName | 0.349 | 0.319 |
| person | `"A"` | `"A"` Surname / GivenName | 0.391 | 0.390 |
| person | `"a"` | `"a"` Surname / GivenName | 0.391 | 0.390 |
| person | `"John Smith 123"` | `"123"` And / SuffixOther | 0.500 | 0.441 |
| person | `"123"` | `"123"` And / Surname | 0.366 | 0.190 |
| person | `"THE CRYSTAL PALACE EARLY LITERACY ZONE, LLC"` | `"LITERACY"` Surname / MiddleName | 0.182 | 0.180 |
| person | `"VALERIA KRYSTAL RUBIO-GONZALEZ"` | `"KRYSTAL"` GivenName / MiddleName | 0.502 | 0.475 |
| person | `"BEAR NECESSITIES PEDIATRIC CANCER FOUNDATION INC."` | `"CANCER"` SuffixOther / GivenName, `"FOUNDATION"` SuffixOther / Surname | 0.131 | 0.125 |
| person | `"TEMPLE SHOLOM OF CHICAGO\""` | `"SHOLOM"` Nickname / Surname, `"OF"` Nickname / SuffixOther, `"CHICAGO\""` Surname / SuffixOther | 0.133 | 0.128 |
| person | `"CB  Scooter Grubbs"` | `"Scooter"` MiddleName / GivenName | 0.274 | 0.268 |
| company | `"John Smith 1/2"` | `"Smith"` CorporationName / CorporationNameBranchType | 0.472 | 0.448 |
| company | `"X"` | `"X"` ShortForm / CorporationName | 0.493 | 0.486 |
| company | `"aka"` | `"aka"` CorporationName / ShortForm | 0.499 | 0.494 |
| company | `"EVANS,  MATTHEW T"` | `"MATTHEW"` CorporationNameOrganization / CorporationName, `"T"` CorporationNameOrganization / CorporationName | 0.431 | 0.369 |
| company | `"FISCHLER,  MATTHEW D"` | `"MATTHEW"` CorporationNameOrganization / CorporationName, `"D"` CorporationNameOrganization / CorporationName | 0.447 | 0.364 |
| company | `"James Bubber Epps"` | `"Epps"` CorporationNameOrganization / CorporationName | 0.506 | 0.482 |


## 2. Why they differ

Features generated (before zero weights are pruned), Rust / CRFsuite:

| model | features | attributes in the dictionary (Rust) |
|---|---|---|
| generic | 112,037 / 112,037 | 69,725 |
| person | 63,740 / 63,740 | 45,075 |
| company | 48,297 / 48,297 | 37,385 |


Objective after the same number of optimizer steps:

| model | steps | Rust (crfs) | CRFsuite |
|---|---|---|---|
| generic | 1 | 17286.237 | 17286.237 |
| generic | 10 | 9269.853 | 9084.256 |
| generic | 50 | 1533.643 | 861.132 |
| generic | 100 | 885.621 | 768.118 |
| generic | 200 | 744.108 | 737.525 |
| generic | 500 | 725.045 | 724.994 |
| generic | stop | 722.543 (1,000 steps) | 722.326 (1,091 steps) |
| person | 1 | 6329.661 | 6329.661 |
| person | 10 | 2868.376 | 2852.310 |
| person | 50 | 521.065 | 458.151 |
| person | 100 | 424.021 | 422.305 |
| person | 200 | 409.721 | 411.071 |
| person | 500 | 407.182 | 407.310 |
| person | stop | 406.680 (1,000 steps) | 406.704 (909 steps) |
| company | 1 | 6898.094 | 6898.094 |
| company | 10 | 2173.047 | 2387.157 |
| company | 50 | 272.591 | 226.363 |
| company | 100 | 213.881 | 208.652 |
| company | 200 | 204.778 | 204.769 |
| company | 500 | 202.796 | 202.917 |
| company | stop | 202.632 (1,000 steps) | 202.682 (839 steps) |


Where each run ends up. "Long" Rust is limited to 2,000 steps; "long" CRFsuite has its `delta` test switched off (`delta=0`, at most 3,000 steps). Numbers in brackets are steps taken. The last four columns are golden strings labelled differently.

| model | Rust long: objective | CRFsuite long: objective | Rust vs CRFsuite (both default) | CRFsuite default vs long | Rust default vs CRFsuite long | Rust long vs CRFsuite long |
|---|---|---|---|---|---|---|
| generic | 721.884 (2,000) | 721.827 (3,000) | 19/5,427 (0.35%) | 10/5,427 (0.18%) | 21/5,427 (0.39%) | 5/5,427 (0.09%) |
| person | 406.579 (2,000) | 406.564 (3,000) | 30/5,427 (0.55%) | 45/5,427 (0.83%) | 51/5,427 (0.94%) | 19/5,427 (0.35%) |
| company | 202.618 (2,000) | 202.615 (3,000) | 6/5,427 (0.11%) | 7/5,427 (0.13%) | 1/5,427 (0.02%) | 1/5,427 (0.02%) |


## 3. How much models vary anyway

pycrfsuite on the same rows in 5 shuffled orders.

| model | comparison | strings differing | tokens differing |
|---|---|---|---|
| generic | shuffled vs shuffled (10 pairs) | 4 to 11, mean 7.0 of 5,427 | 4 to 27, mean 14.8 of 15,892 |
| generic | shuffled vs same order (5) | 7 to 10, mean 8.6 of 5,427 | 12 to 21, mean 16.0 of 15,892 |
| generic | shuffled vs Rust (5) | 17 to 24, mean 20.8 of 5,427 | 31 to 48, mean 41.6 of 15,892 |
| person | shuffled vs shuffled (10 pairs) | 10 to 21, mean 15.4 of 5,427 | 14 to 32, mean 22.0 of 15,892 |
| person | shuffled vs same order (5) | 12 to 26, mean 19.2 of 5,427 | 19 to 39, mean 30.0 of 15,892 |
| person | shuffled vs Rust (5) | 21 to 25, mean 22.8 of 5,427 | 33 to 40, mean 37.4 of 15,892 |
| company | shuffled vs shuffled (10 pairs) | 1 to 5, mean 2.8 of 5,427 | 1 to 5, mean 2.8 of 15,892 |
| company | shuffled vs same order (5) | 2 to 4, mean 2.8 of 5,427 | 2 to 4, mean 2.8 of 15,892 |
| company | shuffled vs Rust (5) | 4 to 8, mean 6.0 of 5,427 | 6 to 10, mean 8.0 of 15,892 |


## 4. Accuracy on labelled data

Upstream's `test_data_labeled.xml`: only 77 rows. Rows whose token sequence is in a model's training data are removed ("dropped"). Differences of one or two strings here mean nothing.

| model | trained by | dropped | token accuracy | whole-string accuracy |
|---|---|---|---|---|
| generic | shipped | 8 of 77 | 100.00% (219/219) | 100.00% (69/69) |
| generic | pycrfsuite | 8 of 77 | 100.00% (219/219) | 100.00% (69/69) |
| generic | Rust | 8 of 77 | 100.00% (219/219) | 100.00% (69/69) |
| person | shipped | 6 of 77 | 62.11% (141/227) | 64.79% (46/71) |
| person | pycrfsuite | 6 of 77 | 62.11% (141/227) | 64.79% (46/71) |
| person | Rust | 6 of 77 | 62.11% (141/227) | 64.79% (46/71) |
| company | shipped | 2 of 77 | 32.08% (77/240) | 29.33% (22/75) |
| company | pycrfsuite | 2 of 77 | 32.08% (77/240) | 29.33% (22/75) |
| company | Rust | 2 of 77 | 32.08% (77/240) | 29.33% (22/75) |


5-fold cross-validation over the training rows (fixed split, `random.Random(0)`; rows with the same tokens share a fold), pooled over the folds. The shipped models cannot be scored this way: they were trained on all rows.

| model | trainer | token accuracy | whole-string accuracy |
|---|---|---|---|
| generic | pycrfsuite | 79.27% (5,762/7,269) | 70.94% (2,141/3,018) |
| generic | Rust | 79.21% (5,758/7,269) | 70.91% (2,140/3,018) |
| person | pycrfsuite | 90.25% (3,905/4,327) | 83.66% (1,884/2,252) |
| person | Rust | 90.32% (3,908/4,327) | 83.75% (1,886/2,252) |
| company | pycrfsuite | 87.32% (2,569/2,942) | 66.19% (507/766) |
| company | Rust | 87.42% (2,572/2,942) | 66.19% (507/766) |


## 5. Cross-model check

Probability CRFsuite gives the labelling that wins. A low value means another labelling is close.

| model | strings | count | median P | P < 0.6 | P < 0.9 |
|---|---|---|---|---|---|
| generic | all golden strings (pycrfsuite, same order) | 5,427 | 0.978 | 334/5,427 (6.15%) | 1,138/5,427 (20.97%) |
| generic | Rust differs from pycrfsuite (pycrfsuite's winner) | 19 | 0.399 | 19/19 (100.00%) | 19/19 (100.00%) |
| generic | any 2 of the 5 shuffled runs differ (lowest winner of the 5) | 15 | 0.462 | 15/15 (100.00%) | 15/15 (100.00%) |
| person | all golden strings (pycrfsuite, same order) | 5,427 | 0.986 | 722/5,427 (13.30%) | 1,440/5,427 (26.53%) |
| person | Rust differs from pycrfsuite (pycrfsuite's winner) | 30 | 0.353 | 30/30 (100.00%) | 30/30 (100.00%) |
| person | any 2 of the 5 shuffled runs differ (lowest winner of the 5) | 30 | 0.334 | 30/30 (100.00%) | 30/30 (100.00%) |
| company | all golden strings (pycrfsuite, same order) | 5,427 | 0.981 | 177/5,427 (3.26%) | 1,051/5,427 (19.37%) |
| company | Rust differs from pycrfsuite (pycrfsuite's winner) | 6 | 0.483 | 6/6 (100.00%) | 6/6 (100.00%) |
| company | any 2 of the 5 shuffled runs differ (lowest winner of the 5) | 6 | 0.478 | 6/6 (100.00%) | 6/6 (100.00%) |


Overlap: how many of the Rust-vs-pycrfsuite disagreements are among the strings on which the shuffled runs disagree, next to the share of all golden strings that are.

| model | Rust disagreements also unstable under shuffling | all strings unstable |
|---|---|---|
| generic | 6/19 (31.58%) | 15/5,427 (0.28%) |
| person | 15/30 (50.00%) | 30/5,427 (0.55%) |
| company | 3/6 (50.00%) | 6/5,427 (0.11%) |

<!-- generated: end -->
