# One page for Kevin: what changed since October

*29 December 2026. Results are from PR #35, and PMData from PR #38. The method in full is in [preregistration.md](preregistration.md).*

**The concordant users are now 190, 294, 473 and 702.** You last saw 190, 702 and 917.

## How the result moved

| Step | Why | Concordant |
|---|---|---|
| October version | | 190, 702, 917 |
| 1. Fairer permutation test | Shuffling single answers assumes one day says nothing about the next, but use carries over from day to day. In simulation, clear carry-over gave 10–24 % false alarms instead of 5 %. We now shuffle blocks of answers: 7 at a time, or 4 for records under 56 answers. | 190, 702 |
| 2. Score only the windows that fit the question | The old mean included windows that skip the past 24 hours, and dropped perfect matches as invalid. We now take the **median** Fisher Z over five windows, and a perfect match counts as the highest value. | **190, 294, 473, 702** |

The five windows are the last 12, 24 and 36 hours, the 24 hours ending 12 hours before the answer, and yesterday.

**917 did not become discordant.** With 9 answers, no result could be significant, so 917 cannot be assessed. The same goes for 328, 398 and 454. The comparison is now 4 concordant against 7 others.

## How often is the score wrong when we know the answer?

Nobody knows which real people report accurately, so we made up studies of 100 people where we do.

| | Accurate people found | Wrongly called concordant |
|---|---|---|
| Inhaler study, old score | 37 of 50 | 0 of 50 |
| Inhaler study, new score | 50 of 50 | 0 of 50 |
| Sleep study, new score | 50 of 50 | 0 of 50 |

It can still miss some: people who counted only the last 12 hours were found 42 % of the time.

**On real sleep data (PMData, open):** 12 of the 15 healthy adults we could assess were concordant between the hours they
reported and their Fitbit. None of 225 mismatched pairs (one person's answers, another's Fitbit) passed. It is a worked
example, not one of the paper's conditions, because these are healthy adults.

## Could people see their own recordings?

If they could, they might copy them, which would raise agreement.

- **Asthma: possible, but not recorded.** People could have checked the FindAir app before answering in Mobistudy, most
  likely those who connected their inhaler every day. No sync times were kept, so we can't tell who did. It is a limitation.
- **Insomnia: one group could, the other could not. We keep both**, because the trial's authors found no meaningful difference
  between them in the average gap between diary and Fitbit. That is evidence for insomnia only. We will also compare the two
  groups day by day.
- **PMData: yes**, which is a limit on that example.

## How firm are the four?

- **The same four** come out with wider windows, with Pearson, with at least 5 or 20 answers per score, without the Fostair users, and under every reading of duplicate rows.
- **473 is the most stable to how the data are read.** It drops out only when missing device data is filled in with random draws, or if we go back to all eight of the old windows.
- **702** drops out only if we both remove windows with no device record and merge puffs within 60 seconds. That leaves about 14 days.
- **190** drops out when we remove windows with no device record, and when we keep only the dates the device was active, which leaves 19 answers.
- **294 is borderline**: 0.54 against a cut-off of 0.5. Using the mean instead of the median drops it.

**Do they just share a slow trend?** Partly. We set each person's answers against someone else's inhaler, and 1 of 140 pairs
passed: both people used a lot in the first month and then little. So we took slow change out of the real pairs:

| | Main score | Slow change removed |
|---|---|---|
| 190 | 0.85 | 0.26 |
| 294 | 0.54 | 0.46 |
| 473 | 0.63 | 0.49 |
| 702 | 0.98 | 0.88 |

A day-to-day match is still there for all four (corrected p = 0.0015), and the false match falls from 0.78 to 0.01. But most of
190's agreement is that its answers and its inhaler both fell over time, and only 702 stays above 0.5.

**What we must say in the paper:** both changes were made after seeing the first AAMOS-00 results. That makes AAMOS-00 the development data. The new studies will be the first asthma and insomnia data the method was not shaped on.

## When the method applies

**The person and the device must measure the same quantity, over the same period, in the same unit.** Asthma does: puffs
against puffs. We also tried an open Parkinson's dataset (COPS), which sets how bad tremor felt against wrist movement.
We left it out because a low score there could mean poor reporting, a poor tremor formula, or two different things.

The conditions are therefore asthma and insomnia. The insomnia and iPREDICT data are requested, not yet received.

## What more data can and cannot tell us

Running the method on more studies shows where it can be used, and how common concordance is in each. It cannot prove that
the people we call concordant truly report accurately, because no study knows that. We therefore do not call the new
studies a validation, and we set no pass mark.

## Decided for the sleep study

- **Categories, as for asthma.** The Fitbit's hours are put into the same categories as the diary answers. If people typed
  their hours freely there are no set answers, so we use half hours and whole hours.
- **No night is dropped for being long.** Asthma drops no extreme values either.

The method was frozen on 1 January 2027 (tag `v2.0.0`), before we received the insomnia or iPREDICT data. Any later change is
reported as a deviation.
