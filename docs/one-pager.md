# One page for Kevin: what changed since October, and what we need to agree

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

## Does the new score work?

We made up studies of 100 people where we know who is accurate.

| | Accurate people found | Wrongly called concordant |
|---|---|---|
| Inhaler study, old score | 37 of 50 | 0 of 50 |
| Inhaler study, new score | 50 of 50 | 0 of 50 |
| Sleep study, new score | 50 of 50 | 0 of 50 |

It can still miss some: people who counted only the last 12 hours were found 42 % of the time.

**On real sleep data (PMData, open):** 12 of the 15 healthy adults we could assess were concordant between the hours they
reported and their Fitbit. None of 225 mismatched pairs (one person's answers, another's Fitbit) passed. They could see
their Fitbit before answering, so agreement may be flattered: this is a worked example, not one of the paper's conditions.

## How firm are the four?

- **The same four** come out with wider windows, with Pearson, with at least 5 or 20 answers per score, without the Fostair users, and under every reading of duplicate rows.
- **473 is the most stable to how the data are read.** It drops out only when missing device data is filled in with random draws, or if we go back to all eight of the old windows.
- **702** drops out only if we both remove windows with no device record and merge puffs within 60 seconds. That leaves about 14 days.
- **190** drops out when we remove windows with no device record, and when we keep only the dates the device was active, which leaves 19 answers.
- **294 is borderline**: 0.54 against a cut-off of 0.5. Using the mean instead of the median drops it.

**What we must say in the paper:** both changes were made after seeing the first AAMOS-00 results. That makes AAMOS-00 the development data, and the new studies the real test.

## When the method applies

**The person and the device must measure the same quantity, over the same period, in the same unit.** Asthma does: puffs
against puffs. We also tried an open Parkinson's dataset (COPS), which sets how bad tremor felt against wrist movement.
We left it out because a low score there could mean poor reporting, a poor tremor formula, or two different things.

The conditions are therefore asthma and insomnia. The insomnia and iPREDICT data are requested, not yet received.

## What we need from you

1. Are you happy with the new score, and with these four as the main result?
2. For the sleep study: ignore nights over 16 hours, and compare the values as recorded, to the half hour and to the hour?
3. Is it right to report the share of concordant people in each new study without setting a pass mark?

Once you agree, we freeze the method and register it on OSF before opening the insomnia or iPREDICT data.
