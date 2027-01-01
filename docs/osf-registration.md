# OSF registration text

> **Draft, 1 January 2027. Not registered.** Paste each answer into the box with the same name.
> Template on OSF: **Secondary Data Preregistration** (for data that already exist).
> Answers are plain text because OSF's boxes do not show tables or formatting.
> `[[ ]]` marks what must be filled in or confirmed first. The full rules are in [preregistration.md](preregistration.md).

**Title:** Day-by-day agreement between self-reports and device records in asthma and insomnia: a frozen method applied to new data

**Description:** We compare what people report each day with what a device recorded, one person at a time. The method was developed on an asthma study (AAMOS-00). Here we fix it before opening two further datasets, one in asthma and one in insomnia, and apply it to them unchanged.

---

## Study Information

### Research questions

1. For how many people does the daily self-report follow the device record, day by day, when both measure the same quantity? We ask this separately in asthma (rescue inhaler use) and insomnia (hours slept).
2. Insomnia only: does the share of concordant people differ between participants who could see their wearable's sleep data and those who could not?

### Hypotheses

Question 1: we make no prediction about the share and set no pass mark. This is estimation.

Question 2: non-directional. The share concordant may differ between the two arms in either direction.

Nobody knows which real people report accurately, so these results cannot show that the people we call concordant truly are. We will not describe them as a validation of the method.

## Data Description

### Datasets used

1. Insomnia: the Novel Insomnia Treatment Experiment (ACTRN12619001636145), a randomised trial of 113 people with insomnia symptoms. They kept a daily sleep diary and wore a Fitbit Alta HR for about five weeks. We use total sleep time from both. The control arm (56 randomised) could not see its Fitbit sleep data and is the primary analysis. The intervention arm (57 randomised) could, and is analysed separately.

2. Asthma: iPREDICT, a 24-week observational study in the United States of people aged 12 and over with severe, uncontrolled asthma; 108 took part. They had a sensor on their rescue inhaler and answered a daily questionnaire that included rescue use in the previous 24 hours. We use the rescue inhaler sensor and that question.

Each dataset is reported on its own. If one never arrives, the other is still reported under this registration.

Two datasets were already analysed and are not part of the new evidence: AAMOS-00 (asthma), on which the method was developed, and PMData (16 healthy adults), a worked example.

### Data availability

Select: **The dataset is available through protected access**

### Data access

Both are available on request: the insomnia data from the trial's authors, and iPREDICT under AstraZeneca's data-sharing policy. Both were requested in December 2026.

### Data identifiers

Insomnia: https://doi.org/10.1093/sleep/zsad167. iPREDICT: https://doi.org/10.1177/17534666241266186

### Access date

Not yet accessed. Neither dataset had been received on the date of this registration. `[[ confirm on the day ]]`

### Data collection procedures

Both are described in the publications linked above. We collected none of the data.

Insomnia: community volunteers with insomnia symptoms, so they may not represent people in clinical care. The wearable estimates sleep from movement and heart rate, and the authors note that it overestimates sleep in people with insomnia. Part of any gap may therefore be the wearable's error.

iPREDICT: of the 108 people, 66 completed and 42 were excluded by its authors for not responding or for missing data. People who stay in a study may report more carefully than those who leave.

### Codebook

iPREDICT: the questionnaire screens are in Supplementary Figure 1 of the publication. Full codebooks have not been received. We will link or describe it when it arrives, if the data agreement allows.

## Variables

### Manipulated variables

None by us. The insomnia trial randomised people to see feedback on their wearable sleep data (intervention) or not (control). We use that assignment for question 2.

### Measured variables

Requirement: the person and the device must measure the same quantity, over the same period, in the same unit.

Insomnia. Self-report: total sleep time for the night, in hours, from the diary. Device: Fitbit total sleep time for the same night, in hours. We use the diary total that the trial's authors compared with the Fitbit, whether it was asked directly or worked out from the other diary answers. Both records are put into the same categories. If the diary offers fixed answers, those are the categories. Otherwise we use half hours and whole hours, which gives 2 analyses.

iPREDICT. Self-report: rescue use in the previous 24 hours. Device: rescue inhaler puffs, counted in five windows: the last 12, 24 and 36 hours before the answer, the 24 hours ending 12 hours before the answer, and the previous calendar day. Each window is read with and without days on which both records are zero, which gives 10 distinct analyses. The maintenance inhaler has its own sensor and is not used. The app asks "How many times did you use a rescue inhaler during the last 24 hours?" and takes a typed number. Nebuliser use is a separate question and is not used. Because the answer counts uses and the sensor counts puffs, puffs within 2 minutes of the one before are counted as one use. Both are compared as the numbers they are, not in bands, because the question has none.

Outcome for each person. Each analysis is a Spearman correlation between self-report and device, turned into Fisher Z. The person's score is the median across analyses. A perfect correlation counts as the highest value. An analysis needs at least 3 answers.

### Missing data

Insomnia: only nights with both records are used. The publication reports low dropout (105 of 113 received their allocated intervention).

iPREDICT: days without an answer are not used. An answer with no recorded puffs in its window counts as zero puffs. We cannot tell a day of no use from a sensor failure, so a sensitivity check drops these windows.

Exact repeats of a device row fall within the 2-minute rule and count once. Nothing is filled in with estimated values. We do not know the amount of missing daily data in either dataset.

### Unit of analysis

The person. Everyone with both records is included, and nobody is removed for their results.

Someone is "not assessable" if they have so few answers, or so little variation, that no result could reach corrected p < 0.05. They are reported separately and never counted as discordant. In made-up sleep data with about 56 people in a group, this needed roughly 21 nights with both records.

Largest possible samples: insomnia 56 control and 57 intervention; iPREDICT 108. We expect fewer once people without enough data are set aside.

### Statistical outliers

None are defined or removed. Long and short nights, and days of heavy inhaler use, are kept. Spearman correlation uses ranks, which limits the effect of extreme values.

### Sampling weights

None.

## Knowledge of Data

### Prior Publication/Dissemination

No author has worked on the insomnia trial or iPREDICT. The authors have a manuscript in revision on AAMOS-00, the development data.

### Prior knowledge

We have not seen any data from either study. We have read both publications and the iPREDICT supplement, which shows the questionnaire.

Insomnia: the authors report no meaningful difference between the arms in the average gap between diary and Fitbit sleep (p > 0.40). That is the average gap, not day-by-day agreement, but it bears on question 2.

iPREDICT: the authors report that self-reported and device-measured rescue use strongly overlapped.

AAMOS-00 and PMData were fully known when the method was fixed. In AAMOS-00, 4 of the 11 people who could be assessed were concordant. The score and the test were both changed after we had seen AAMOS-00 results. In PMData, 12 of 15 were concordant. Its sleep categories were changed after we had seen that result, and the same 12 people were concordant either way.

We also ran an open Parkinson's dataset (COPS, https://doi.org/10.17605/OSF.IO/5XVWN) and excluded it because it does not meet the requirement: people rated how bad their tremor felt, while the device measured wrist movement. 1 of 40 people was concordant.

## Analyses

### Statistical models

Question 1. For each person, a two-tailed permutation test asks whether the score is further from its chance level than shuffled answers produce, where the chance level is the average score of the shuffled answers. Answers are shuffled in blocks of consecutive answers, because one day's use or sleep can carry over to the next: 7 answers per block for people with 56 or more, otherwise 4. We use 10,000 permutations, or 100 per person in the group if that is more, with random seed 42.

We report, for each dataset and arm: people included, assessable and concordant, and the share concordant among those assessable, with an exact 95% confidence interval.

Question 2. We report the difference between the two arms in the share concordant, with a Newcombe 95% confidence interval. An interval that includes zero would not prove that seeing the device has no effect.

### Effect size

A score of at least 0.5 (Fisher Z, a correlation of about 0.46) is required to call a person concordant. We predict no group-level effect.

### Statistical power

The sample size is fixed by the existing data. We made up groups the size of one insomnia arm (56 people, 29 nights with both records; nightly sleep varying by 1.2 hours) and counted how many were called concordant out of 112 people at each setting:

- answers typically 0.5 hours off: 112 (100%)
- 1 hour off: 98 (88%)
- 1.5 hours off: 56 (50%)
- 2 hours off: 25 (22%)
- answers unrelated to the device: 0

So the method can miss people whose reports are only roughly right, and a low share should not be read as poor reporting by everyone else.

### Inference criteria

A person is concordant if their score is at least 0.5 and their p-value is below 0.05 after Bonferroni correction for the people with a score in the same group. Tests are two-tailed. No threshold is set for the share of people who are concordant.

### Assumption Violation/Model Non-Convergence

No model is fitted. If a record never changes in an analysis, no correlation can be calculated and that analysis is left out for that person.

The only things that may change once data arrive are those needed to read the files: file and column names, units, which sensor is which, and how answer labels map to numbers, including codes for a missing answer. These are committed to the public repository before any test is run. Any other change is reported as a deviation, with the registered result beside it.

### Reliability and Robustness Testing

These never replace the main result.

Every dataset:
- Mismatched people: each person's answers are tested against the devices of up to 15 others in the same group, to see how often two unrelated records are called concordant.
- Slow trends: each record's own 29-answer running mean is subtracted and the score and test are repeated, to see whether the match is day by day or only a shared drift.
- Cut-offs of 0.1, 0.25, 0.75 and 0.9 instead of 0.5.

Inhaler data only:
- Windows with no device record dropped instead of counted as zero.
- Dates limited to the questionnaire period, the device period, or both.
- Every puff counted instead of uses.
- Two further windows added: the last 48 hours, and the 24 hours ending 24 hours before the answer.
- Mean instead of median score.

### Exploratory analysis

None planned. Anything added later will be labelled exploratory.

---

## Other fields OSF may ask for

- **Code:** https://github.com/dipo101/aamos-discrepancy-analysis, tag `v2.0.0`, commit `[[ copy from the tag's page on GitHub ]]`
- **Contributors:** both authors (agreement confirmed 1 January 2027); add them on OSF
- **Licence:** chosen on OSF. The form has no conflict-of-interest box; that goes in the paper.
