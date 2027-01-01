# Frozen method

> **Status: frozen at tag `v2.0.0`, 1 January 2027** (commit `49e21f6`), before any insomnia or iPREDICT data were received. The public tag is the dated record; the method is not on a registry. The one-page background is in [one-pager.md](one-pager.md).

## 1. What we already know

| Data | Role | Seen? |
|---|---|---|
| AAMOS-00 (asthma, 15 people with enough data) | Development. Every choice below was made with its results known. | Yes |
| iPREDICT (asthma, 108 people started, 24 weeks) | New data, method applied unchanged | No. Requested December 2026. We have read the publication and its supplement. It reports that device and self-reported rescue use overlapped strongly. |
| Insomnia wearable-feedback trial (ACTRN12619001636145, 113 randomised, about 29 diary nights each) | New data, method applied unchanged | No. Requested 28 December 2026. We have read the publication. |
| PMData (16 healthy adults, about 5 months, open: osf.io/vx4bk) | Worked example only. It counts towards no conclusion about a condition. | Yes, run 29 December 2026: 12 of the 15 people who could be assessed were concordant. |

The PMData settings and night rules were committed before its two records were compared. Two sleep settings were changed
afterwards, on 29 December 2026, with that result known:

- **No upper limit on hours slept.** The first run treated anything over 16 hours as missing. Asthma drops no extreme
  values, and long nights can be real. PMData has no night over 16 hours, so nothing was affected.
- **Sleep is compared in categories, as asthma is.** The first run also compared the values as recorded and to the half
  hour, which is finer than PMData's whole-hour answers.

The same 12 of 15 people are concordant either way.

## 2. Question and requirement

For how many people does the self-report follow the device record, day by day, when both measure the same quantity?

We make no prediction about the share, and there is no pass mark.

**What this cannot show.** Nobody knows which real people report accurately, so no dataset, however large, can prove that
the people we call concordant truly are. Running the method on more data shows where it can be used and how common
concordance is there. It does not validate the method. What can be checked is how often it is wrong when the answer is
known: in made-up studies, and when one person's answers are set against another person's device.

**Requirement: the person and the device must measure the same quantity, over the same period, in the same unit.**
Otherwise a low score cannot be read: it could mean poor reporting, or that the two were never measuring the same thing.

| Study | Person | Device | Meets it? |
|---|---|---|---|
| AAMOS-00 | puffs, past 24 h | puffs | Yes |
| iPREDICT | number of times a rescue inhaler was used, past 24 h, typed | puffs, grouped into uses | Yes. The app screens (Supplementary Figure 1 of the paper) show that nebuliser use is a separate question, which we do not use |
| Insomnia | hours slept that night: the diary total that the trial's authors compared with the Fitbit, asked directly or worked out from other diary answers | hours slept that night | Yes, but the wearable estimates sleep from movement and heart rate, so part of a gap may be its error |
| PMData | hours slept, answered daily | hours slept that night | Yes, with the same limit. People could also see their Fitbit before answering, which may raise agreement |
| COPS (Parkinson's) | how bad tremor felt, each hour | wrist movement, turned into tremor by a formula | **No. Excluded** |

We ran COPS (doi:10.17605/OSF.IO/5XVWN) before excluding it: 1 of the 40 people who could be assessed was concordant.
The mismatch was noted in these documents before that run. It is the reason for the exclusion, and the example behind
the requirement.

## 3. Who is included

- Everyone with both records. Nobody is removed for their results.
- For every study we report whether people could see their own device readings, which might raise agreement:
  - **AAMOS-00: possible, but not recorded.** Participants used two apps: FindAir for the inhaler and Mobistudy for the
    questionnaire. The study team confirms that someone could have checked FindAir before answering, most likely people who
    connected their inhaler to the app every day. Neither the public dataset nor the raw FindAir data records when inhalers
    were connected, so we cannot tell who did. This is a limitation.
  - **Insomnia: one arm could, the other could not. Both are kept**, because the trial itself (PMC10485571) found that the
    average gap between diary and Fitbit sleep did not differ meaningfully between them (p > 0.40). This applies to
    insomnia only, and to the average gap rather than day-by-day agreement, which section 5 compares.
  - **PMData: yes.** iPREDICT: to be checked when the data arrive.
- iPREDICT: reliever sensors only. The maintenance inhaler has its own sensor.
- Insomnia: the **control arm** is the primary analysis, because its Fitbit sleep was hidden from participants. The
  other arm is analysed separately.

## 4. The method

| Step | Rule |
|---|---|
| Inhaler data | Count device puffs in five windows: last 12, 24 and 36 h, the 24 h ending 12 h before the answer, and yesterday. Each is read with the published categorisation methods, with and without days where both records are zero: 40 distinct analyses. |
| iPREDICT | The question asks for uses, and one use is often two puffs. A puff within 2 minutes of the one before counts as the same use. Answers are typed numbers, so both records are compared as they are and not in AAMOS-00's answer ranges: 10 distinct analyses. |
| Sleep data | One device value and one diary value per night. As for the inhaler, the device value is put into the same categories as the answer. If the diary offers fixed answers, those are the categories: 1 analysis. Otherwise (hours typed freely, or worked out) there are none, so we use half hours and whole hours: 2 analyses. No night is dropped for being long or short. |
| No device record in a window | Zero puffs |
| Repeated device rows | Exact repeats dropped |
| Score | Spearman correlation per analysis, turned into Fisher Z. A person's score is the **median**. A perfect correlation counts as the highest value (Z of 0.999). At least 3 answers per analysis. |
| Test | Two-tailed permutation test centred on the null's own mean. Blocks of consecutive answers are shuffled: 7 answers for records of 56 or more, otherwise 4. 10,000 permutations, or 100 per person if that is more. Seed 42. |
| Correction | Bonferroni over the people with a score in the same group |
| **Concordant** | Score ≥ 0.5 **and** corrected p < 0.05 |
| **Not assessable** | So few answers, or so little variation, that no result could reach corrected p < 0.05. Reported separately and never counted as discordant. |

## 5. What we report

For each study and group: people included, assessable and concordant, and the share concordant among those assessable
with an exact 95 % confidence interval.

**Insomnia only: does seeing the device raise agreement?** One arm could see its Fitbit sleep every day and the other could
not. We report the difference between the arms in the share concordant, with a 95 % confidence interval (Newcombe; `run_dataset.py` writes it to `comparison.csv`). The trial's authors
found no meaningful difference in the average gap between diary and Fitbit, which is a different measure from following it
day by day. An interval that includes zero would not prove that seeing the device has no effect.

## 6. Sensitivity checks

These never replace the main result.

| Check | Studies |
|---|---|
| Windows with no device record dropped instead of counted as zero | Inhaler |
| Dates limited to the questionnaire period, the device period, or both | Inhaler |
| Repeated device rows all kept, or puffs within 60 s merged | AAMOS-00 |
| Every puff counted instead of uses (`--every-puff`) | iPREDICT |
| Cut-off at 0.1, 0.25, 0.75 and 0.9 (from the scores in `people.csv`) | All |
| Wider windows (adds the last 48 h, and the 24 h ending 24 h before the answer) | Inhaler |
| Mean instead of median. It leaves perfect correlations out, because their Fisher Z is infinite; someone with only perfect ones gets no score. With one or two analyses it equals the median, so it says nothing new for sleep | Inhaler |

Two further checks are run on **every** study with `scripts/check_dataset.py`:

| Check | Question | How |
|---|---|---|
| Mismatched people | How often does the method call two unrelated records concordant? | Each person's answers are set against the devices of up to 15 others in the same group, lined up on their first answers and cut to the shorter record. Each pair is judged exactly as a real one. |
| Slow trends | Do the two records match day by day, or do they only rise and fall together over weeks? | Each record's own running mean (29 answers, centred) is subtracted in every analysis, and the score and test are repeated. A sudden change is only partly removed. |

Both were added on 29 December 2026 after seeing these AAMOS-00 and PMData results:

| | AAMOS-00 | PMData |
|---|---|---|
| Mismatched pairs called concordant | 1 of 140 | 0 of 225 |
| Mismatched pairs with uncorrected p < 0.05 | 20 % | 7 % |
| Concordant people still at 0.5 or above without slow trends | 1 of 4 (702) | 12 of 12 |
| Concordant people with corrected p < 0.05 without slow trends | 4 of 4 | 12 of 12 |

At the size of the insomnia trial (two groups of 56, 35 nights), 1 of 1,514 made-up mismatched pairs was called concordant.

The 20 % shows that the p-value alone is not enough when use changes slowly. The 0.5 cut-off is what stops nearly all of
these pairs.

We do **not** plan to fill in missing device data with random draws. In a made-up study with complete device data it
found only 24 of 50 accurate people, against 50 of 50 without it.

## 7. What may still change once data arrive

Only what is needed to read the files: file and column names, units, which sensor is which, and how answer labels map
to numbers, including codes that stand for a missing answer. These go in the study's settings file, are filled in from the data dictionary, and are committed before the
test is run. Anything else is reported as a deviation, with the result under the frozen method alongside.

## 8. Freezing

- [x] Main score and the four AAMOS-00 users: decided 28 December 2026
- [x] Sleep categories, and no limit on hours: decided 29 December 2026
- [x] iPREDICT uses and typed numbers, and which insomnia diary total: decided 1 January 2027, before any of the data arrived
- [x] Code tagged `v2.0.0` on commit `49e21f6471f0270d909f5a2ca95564d3008180f5`: 1 January 2027. The tag is never moved or deleted.

## 9. Run

```bash
python scripts/run_dataset.py ipredict --check       # reads the files and lists problems; tests nothing
python scripts/run_dataset.py ipredict --workers 6
python scripts/run_dataset.py ipredict --workers 6 --score wide    # or --score mean
python scripts/check_dataset.py ipredict mismatched --workers 6    # or trend
```

A made-up study of 100 people takes under a minute on a laptop.
