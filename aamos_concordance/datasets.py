"""Dataset settings: everything the analysis must know about a study, in one TOML file.

The method compares two records of the *same quantity* for one person, made
repeatedly: a device record and a self-report. Two kinds of study fit:

* ``events``: the device logs time-stamped events and the person reports a
  count for a recent period (inhaler puffs). The events are counted in the
  windows of the 132-configuration multiverse, as for AAMOS-00.
* ``paired``: device and person each give one value per day or night in the
  same unit (hours of sleep). Nothing needs counting; the only analytical
  choice is how finely the values are read (``round_to``).

A settings file maps the study's own files and columns onto the canonical
frames below, so nothing about a study is written into the code:

* report: ``user_key``, ``date`` (day number), ``time``, ``daily_relief_inhaler``
  (the reported value; the name is AAMOS-00's), ``group``
* device, events: ``user_key``, ``date``, ``time``, ``name``
* device, paired: ``user_key``, ``date``, ``value``

People keep their study id in ``person``; ``user_key`` is an integer (the id
itself when it is one). Loading stops with an explanation, rather than
guessing, when an answer has no mapping, when a person has two values for one
night, or when a column is missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .duplicates import _seconds, _window_keep

SETTINGS_DIR = Path(__file__).resolve().parent / "dataset_settings"
KINDS = ("events", "paired")
REPORT_VALUE = "daily_relief_inhaler"
TO_FILL_IN = "FILL IN"


class DatasetError(ValueError):
    """The settings or the files do not describe a dataset the method can use."""


@dataclass(frozen=True)
class Columns:
    """One file and which of its columns hold what. ``datetime`` replaces ``day`` and ``time`` when given."""

    file: str
    person: str
    day: Optional[str] = None
    time: Optional[str] = None
    datetime: Optional[str] = None
    value: Optional[str] = None
    group: Optional[str] = None
    name: Optional[str] = None
    scale: float = 1.0                        # multiplies ``value``, e.g. 1/60 when a file is in minutes and `unit` is hours
    keep: Mapping[str, Tuple] = field(default_factory=dict)  # column -> values to keep, e.g. reliever sensors only


@dataclass(frozen=True)
class DatasetSettings:
    name: str
    kind: str
    description: str
    unit: str
    report: Columns
    device: Columns
    people: Optional[Tuple] = None            # fixed list of ids; None = everyone with both records
    primary_group: Optional[str] = None       # e.g. a trial arm; other groups are analysed separately
    answer_values: Optional[Mapping[str, float]] = None  # answer label -> number (the lower bound of a band)
    top_answer: Optional[float] = None        # events: the answer meaning "this many or more"
    typed_counts: bool = False                # events: answers are typed numbers, so neither record is put into bands
    use_gap_seconds: Optional[float] = None   # events: the question asks for uses; events this close to the one before are one use
    valid_range: Optional[Tuple[float, float]] = None    # paired: values outside are treated as missing
    round_to: Tuple[float, ...] = (0.0,)      # paired: 0 = as recorded, otherwise rounded to this step
    exclusions: Mapping[str, Tuple] = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise DatasetError(f"{self.name}: kind must be one of {KINDS}, got {self.kind!r}")
        if self.report.value is None:
            raise DatasetError(f"{self.name}: [report] needs `value`, the column holding the answer")
        for part, c in (("report", self.report), ("device", self.device)):
            if c.datetime is None and c.day is None:
                raise DatasetError(f"{self.name}: [{part}] needs `datetime` or `day`")
        if self.kind == "events" and self.device.datetime is None and self.device.time is None:
            raise DatasetError(f"{self.name}: [device] events need a time of day (`time` or `datetime`)")
        if self.kind == "events" and self.report.datetime is None and self.report.time is None:
            raise DatasetError(f"{self.name}: [report] needs the time of the answer to place its windows (`time` or `datetime`)")
        if self.kind == "paired" and self.device.value is None:
            raise DatasetError(f"{self.name}: [device] needs `value` for a paired dataset")
        if self.kind == "paired" and (self.typed_counts or self.use_gap_seconds is not None):
            raise DatasetError(f"{self.name}: typed_counts and use_gap_seconds are for events datasets")
        if self.typed_counts and (self.answer_values is not None or self.top_answer is not None):
            raise DatasetError(f"{self.name}: answers are either typed numbers (typed_counts) or labels (answer_values, top_answer)")
        if not self.round_to or any(r < 0 for r in self.round_to) or len(set(self.round_to)) != len(self.round_to):
            raise DatasetError(f"{self.name}: round_to needs distinct steps of 0 or more")

    @property
    def unfinished(self) -> List[str]:
        """Settings still marked ``FILL IN`` because the study's files have not arrived."""
        out = [f"{part}.{k}" for part, c in (("report", self.report), ("device", self.device))
               for k, v in vars(c).items() if isinstance(v, str) and v.startswith(TO_FILL_IN)]
        if (self.primary_group or "").startswith(TO_FILL_IN):
            out.append("primary_group")
        return out + (["answer_values"] if self.answer_values is not None and TO_FILL_IN in self.answer_values else [])


def _columns(part: dict) -> Columns:
    part = dict(part)
    keep = {k: tuple(v) for k, v in part.pop("keep", {}).items()}
    return Columns(**part, keep=keep)


def read_settings(name_or_path: "str | Path") -> DatasetSettings:
    """Settings by name (``aamos00``) or from a TOML file."""
    import tomllib  # here so that importing the package does not need Python 3.11

    p = Path(name_or_path)
    if p.suffix != ".toml":
        p = SETTINGS_DIR / f"{name_or_path}.toml"
    if not p.exists():
        raise DatasetError(f"no settings file {p}; available: {sorted(x.stem for x in SETTINGS_DIR.glob('*.toml'))}")
    raw = tomllib.loads(p.read_text())
    try:
        for key in ("people", "valid_range", "round_to"):
            if key in raw:
                raw[key] = tuple(raw[key])
        raw["exclusions"] = {k: tuple(v) for k, v in raw.get("exclusions", {}).items()}
        return DatasetSettings(**{**raw, "report": _columns(raw["report"]), "device": _columns(raw["device"])})
    except (TypeError, KeyError) as exc:
        raise DatasetError(f"{p.name}: {exc}") from exc


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

@dataclass
class Dataset:
    settings: DatasetSettings
    report: pd.DataFrame
    device: pd.DataFrame
    people: pd.DataFrame          # user_key, person, group: everyone who can be analysed
    notes: List[str]              # what was left out and why, in words

    def group_names(self) -> List[str]:
        names = sorted(self.people["group"].unique())
        first = self.settings.primary_group
        return [first, *[g for g in names if g != first]] if first else names


BLANK = ("", "NA", "N/A", "n/a", "NaN", "nan", "NULL", "null")


def _read(directory: Path, c: Columns, part: str, dataset: str, labels: Sequence[str] = ()) -> pd.DataFrame:
    path = directory / c.file
    if not path.exists():
        raise DatasetError(f"{dataset}: [{part}] file not found: {path}")
    # pandas would read an answer such as "None" as blank and lose every zero, so only BLANK counts, minus known labels
    df = pd.read_csv(path, dtype={c.person: str}, keep_default_na=False, na_values=[b for b in BLANK if b not in labels])
    needed = [v for k, v in vars(c).items() if k not in ("file", "keep", "scale") and v] + list(c.keep)
    missing = [v for v in needed if v not in df.columns]
    if missing:
        raise DatasetError(f"{dataset}: {c.file} has no column {missing}. It has {list(df.columns)}")
    for col, values in c.keep.items():
        df = df[df[col].isin(values)]
    return df[df[c.person].notna()].reset_index(drop=True)


def _when(df: pd.DataFrame, c: Columns, label: str) -> pd.DataFrame:
    """``stamp`` (absolute, or None for plain day numbers), ``date`` and ``time`` for each row."""
    if c.datetime:
        t = pd.to_datetime(df[c.datetime], errors="coerce")
        if t.isna().any():
            raise DatasetError(f"{label}: {int(t.isna().sum())} unreadable dates in {c.datetime!r}")
        return pd.DataFrame({"day": t.dt.normalize(), "time": t.dt.strftime("%H:%M:%S")})
    day = df[c.day]
    if not pd.api.types.is_numeric_dtype(day):
        day = pd.to_datetime(day, errors="coerce").dt.normalize()
    if day.isna().any():
        raise DatasetError(f"{label}: {int(day.isna().sum())} unreadable days in {c.day!r}")
    return pd.DataFrame({"day": day, "time": df[c.time].astype(str) if c.time else "00:00:00"})


def _one_row_per_use(dev: pd.DataFrame, gap: float) -> pd.DataFrame:
    """The first event of every run of events that follow each other within ``gap`` seconds (same person, same device name)."""
    t = pd.Series(_seconds(dev), index=dev.index)
    first = []
    for _, rows in t.groupby([dev["user_key"], dev["name"]], sort=False):
        rows = rows.sort_values(kind="stable")
        first += list(rows.index[_window_keep(rows.to_numpy(), "chain", gap)])
    return dev.loc[sorted(first)]


def load_dataset(settings: DatasetSettings, directory: "str | Path") -> Dataset:
    """Read a study's files into the canonical frames and say what was left out."""
    s, d, notes = settings, Path(directory), []
    if s.unfinished:
        raise DatasetError(f"{s.name}: these settings still need filling in: {', '.join(s.unfinished)}")
    rep_raw, dev_raw = _read(d, s.report, "report", s.name, tuple(s.answer_values or ())), _read(d, s.device, "device", s.name)
    rep = _when(rep_raw, s.report, f"{s.name} report").assign(person=rep_raw[s.report.person].str.strip())
    dev = _when(dev_raw, s.device, f"{s.name} device").assign(person=dev_raw[s.device.person].str.strip())
    if pd.api.types.is_numeric_dtype(rep["day"]) != pd.api.types.is_numeric_dtype(dev["day"]):
        raise DatasetError(f"{s.name}: one file uses day numbers and the other dates, so they cannot be lined up")

    answers = rep_raw[s.report.value]
    if s.answer_values is not None:
        labels = answers.astype("string").str.strip()
        unknown = sorted(set(labels.dropna()) - set(s.answer_values))
        if unknown:
            raise DatasetError(f"{s.name}: answers with no value in answer_values: {unknown[:10]}")
        answers = labels.map(s.answer_values)
    values = pd.to_numeric(answers, errors="coerce")
    unreadable = int((values.isna() & answers.notna()).sum())
    if unreadable:
        raise DatasetError(f"{s.name}: {unreadable} answers in {s.report.value!r} are not numbers; "
                           f"list them under [answer_values]. Examples: {answers[values.isna() & answers.notna()].unique()[:5].tolist()}")
    rep[REPORT_VALUE] = values.astype(float) * (1.0 if s.answer_values is not None else s.report.scale)
    rep["group"] = rep_raw[s.report.group].astype("string").fillna("(none)") if s.report.group else "all"
    if s.kind == "events":
        dev["name"] = dev_raw[s.device.name].astype(str) if s.device.name else "device"
    else:
        dev["value"] = pd.to_numeric(dev_raw[s.device.value], errors="coerce").astype(float) * s.device.scale

    if s.valid_range is not None:
        lo, hi = s.valid_range
        for frame, col, who in ((rep, REPORT_VALUE, "reported"), (dev, "value", "device")):
            bad = frame[col].notna() & ~frame[col].between(lo, hi)
            if bad.any():
                notes.append(f"{int(bad.sum())} {who} values outside {lo:g}-{hi:g} {s.unit} treated as missing")
                frame.loc[bad, col] = np.nan
    if rep[REPORT_VALUE].isna().any():
        notes.append(f"{int(rep[REPORT_VALUE].isna().sum())} answers left blank and dropped")
        rep = rep[rep[REPORT_VALUE].notna()]
    if s.kind == "paired":
        dev = dev[dev["value"].notna()]
        for frame, who in ((rep, "reported"), (dev, "device")):
            twice = frame.duplicated(["person", "day"], keep=False)
            if twice.any():
                raise DatasetError(f"{s.name}: {int(twice.sum())} {who} rows share a person and a day; "
                                   "decide which to use (e.g. main sleep only) and filter the file first")

    if rep.groupby("person")["group"].nunique().max() > 1:
        raise DatasetError(f"{s.name}: some people appear in more than one group")
    ids = sorted(set(rep["person"]) & set(dev["person"]))
    for who, frame, other in (("answers but no device record", rep, dev), ("device records but no answers", dev, rep)):
        n = len(set(frame["person"]) - set(other["person"]))
        if n:
            notes.append(f"{n} people have {who} and are left out")
    if s.people is not None:
        wanted = {str(x) for x in s.people}
        absent = sorted(wanted - set(ids))
        if absent:
            raise DatasetError(f"{s.name}: listed people without both records: {absent}")
        dropped = len(set(ids) - wanted)
        if dropped:
            notes.append(f"{dropped} people are not on the settings' list and are left out")
        ids = [x for x in ids if x in wanted]
    if not ids:
        raise DatasetError(f"{s.name}: nobody has both an answer and a device record")

    numeric = all(x.isdigit() for x in ids)
    ids = sorted(ids, key=int) if numeric else ids
    key = {x: int(x) if numeric else i for i, x in enumerate(ids, 1)}
    rep, dev = (f[f["person"].isin(key)].copy() for f in (rep, dev))
    for f in (rep, dev):
        f["user_key"] = f["person"].map(key).astype("int64")
    if not pd.api.types.is_numeric_dtype(rep["day"]):  # dates -> day numbers from each person's first record
        first = pd.concat([rep, dev]).groupby("user_key")["day"].min()
        for f in (rep, dev):
            f["day"] = (f["day"] - f["user_key"].map(first)).dt.days
    for f in (rep, dev):
        if not np.array_equal(f["day"], f["day"].astype(int)):
            raise DatasetError(f"{s.name}: day numbers must be whole days")
        f["date"] = f["day"].astype("int64")
    if s.use_gap_seconds is not None:
        dev, n = _one_row_per_use(dev, s.use_gap_seconds), len(dev)
        notes.append(f"{n - len(dev)} of {n} device rows came within {s.use_gap_seconds:g} s of the one before and count as the same use")
    people = rep.drop_duplicates("user_key")[["user_key", "person", "group"]].sort_values("user_key").reset_index(drop=True)
    if s.primary_group is not None and s.primary_group not in set(people["group"]):
        raise DatasetError(f"{s.name}: primary_group {s.primary_group!r} not found; groups are {sorted(people['group'].unique())}")
    return Dataset(
        settings=s, people=people, notes=notes,
        report=rep[["user_key", "date", "time", REPORT_VALUE, "group"]].reset_index(drop=True),
        device=dev[["user_key", "date", "time", "name"] if s.kind == "events" else ["user_key", "date", "value"]].reset_index(drop=True),
    )
