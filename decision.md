# Project 8: the decision

**Deployment (from comparison.ipynb, written before any fit):** a hospital cytology lab scores each breast fine-needle-aspirate case as its measurements arrive, about 20 to 40 a day, one at a time, within a second. The cytopathologist uses the probability to decide on a second read and must be able to check why the model said what it did. The primary metric is log-loss, because a confidently wrong score is the most harmful output.

## The decision

**WE CHOOSE** KNN: 43 neighbours, distance-weighted, Euclidean distance on standardised features.

**BECAUSE**
- **The evidence on the metric does not favour KNN, and that is not hidden.** The SVM is clearly better on log-loss: 0.080 against 0.145 in cross-validation, ahead on all 25 paired folds, mean gap 0.065 (sd 0.026, corrected t 4.7).
- **But the gap is in the probabilities, not the ranking.** On ROC-AUC the two are not shown to be different (0.994 against 0.991; difference 0.0035, sd 0.0045). And the SVM was the only model given a calibration step, which works exactly on the probabilities. Both clearly beat Naive Bayes (by 0.37 and 0.43).
- **On the harm the metric was chosen to catch, KNN was as safe as the SVM.** Neither made a single confidently wrong prediction on the test set (0 of KNN's 53 predictions above 0.99 or below 0.01 were wrong, and 0 of the SVM's 75). KNN's worst single case cost less than the SVM's (2.0 against 2.6). KNN's extra log-loss comes from hedging: probabilities nearer the middle. In this workflow that sends more cases for a careful look, which is the safe direction.
- **The deployment requires an explanation the pathologist can check, and only KNN gives one.** It shows the past cases this one most resembles, with their confirmed diagnoses. On the hardest test case (case 27, malignant), KNN's probability was only 0.35, but 6 of its 10 nearest past cases were malignant, including the 2 nearest. A pathologist shown that list would know to look carefully. The SVM got that case right (0.91), but its decision is spread across all 52 support vectors (kernel values 0.82 to 1.0, the top 10 carrying 23%), so it can only say "this far on the malignant side".
- **Cost does not matter here.** 455 distances per case at 40 cases a day is nothing.

**WE GIVE UP**
- **The SVM's better probabilities:** 0.065 lower log-loss in CV, and 0.074 against 0.135 on the test set.
- **Fewer missed cancers at the default 0.5 threshold:** the SVM missed 2 of the 42 test cancers, KNN 6. This is the most serious cost. It means KNN's second-read cut-off must be set below 0.5, from cross-validation on the training data before going live, never from the test set.
- **A smaller model:** the SVM stores 1,616 numbers against KNN's 14,105, and does 52 kernel evaluations per case against 455 distances. KNN also has to keep every past patient's measurements on hand, which the hospital's data governance must allow.
- **From Naive Bayes:** 122 numbers and a per-feature account. But its per-feature account is the one that was wrong: it counted the near-duplicate size features nine times and gave case 27 a probability of 0.0001.

**WE WOULD RECONSIDER IF**
- **Platt calibration doesn't close the gap.** Wrap KNN in the same Platt calibration the SVM had and score it on the same 25 folds with the same splitter. If it still trails the SVM's log-loss by more than one paired sd (0.026), the gap is model quality, not calibration. Then we switch to the SVM, and show the nearest past cases as a separate reference display. This check takes one cross_validate call on training data, so it can be run before go-live.
- **The live scores stop matching outcomes.** In the first three months of live use, compare each month's cases with their final diagnoses. If cases KNN scores between 0.2 and 0.5 turn out malignant more often than their probabilities say (for example, more than half of them), KNN's hedging is hiding risk rather than flagging it, and the choice should be revisited.

## Would the choice change for the opposite deployment?

**Yes.** Suppose the same model scored a nightly batch of, say, 50,000 archived screening records, with no person reading each score and no explanation needed. Then the explanation argument disappears, and what is left is the evidence: the SVM is clearly better on log-loss (all 25 folds), missed fewer cancers on the test set, stores about a ninth as many numbers, and does 52 kernel evaluations per row instead of 455 distances. It also does not have to keep every patient's raw measurements, only 52 support vectors. We would choose the SVM. Naive Bayes stays out in both cases: it is the cheapest by far, but its 6 confident errors on 114 test cases rule it out for any use where its probabilities are acted on.

## The limitations of the paired comparison, applied to these numbers

**The folds reuse the tuning data.** Each model's score is the best of its 20 search candidates on the same 25 folds it is then compared on, so every score is optimistic. For KNN and the SVM the runner-up candidate is within 0.003 of the best and the fifth-best within 0.010 to 0.014, so the optimism is roughly 0.01. The SVM-KNN gap is 0.065, about six times larger, so reuse cannot reverse it. Naive Bayes's search surface is steeper and its best value sat near the edge of the searched range, so its estimate is the least reliable. But it trails by 0.37, and even a much better smoothing value could not change its ranking (its ROC-AUC is also the lowest).

**Repeated folds are not independent.** The 25 differences share training rows (every pair of folds overlaps heavily), so their standard deviation understates the true uncertainty, and a naive t-test would be overconfident. Applying the Nadeau-Bengio correction shrinks the t-statistics from 12.6 to 4.7 (SVM vs KNN), 7.9 to 2.9 (SVM vs Naive Bayes) and 6.8 to 2.5 (KNN vs Naive Bayes). All three stay above about 2, so the log-loss conclusions survive. KNN vs Naive Bayes is the most fragile, because Naive Bayes's fold losses swing widely.

Neither limitation touches the point the decision rests on: KNN and the SVM rank cases indistinguishably, and the SVM's lead is in calibrated probabilities. That is a finding about the comparison's one deliberate asymmetry, and the reconsideration condition tests it directly.
