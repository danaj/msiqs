#!/usr/bin/env python3
"""Plot relation growth and LP-free yield from an SIQS journal."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import math
from pathlib import Path
import runpy
import sys
from typing import NamedTuple


inspector = runpy.run_path(str(Path(__file__).with_name("journal-info.py")))
Journal = inspector["Journal"]
InvalidJournal = inspector["InvalidJournal"]

LENGTH_KEYS = [f"length_{i}" for i in range(1, 8)] + ["length_8plus"]
ORIGINAL_COLOR = "#2f6da8"
FULL_COLOR = "#0b796b"
YIELD_COLOR = "#714ca9"


class Batch(NamedTuple):
    run: int
    elapsed_us: int
    originals: int
    full: int
    lengths: tuple


class GrowthJournal(Journal):
    def __init__(self, path):
        super().__init__(path, detail=False)
        self.batches = defaultdict(list)

    def batch(self, reader, count, run, elapsed, bad_clock):
        super().batch(reader, count, run, elapsed, bad_clock)
        ctx = self.active
        progress = ctx["snapshot"]
        lengths = tuple(progress[key] for key in LENGTH_KEYS)
        self.batches[ctx["id"]].append(
            Batch(run, elapsed, ctx["raw_count"], progress["full_relations"], lengths)
        )

    def run_offsets(self):
        durations = {run["id"]: run["elapsed_us"] for run in self.runs}
        for series in self.batches.values():
            for batch in series:
                durations[batch.run] = max(durations[batch.run], batch.elapsed_us)
        total = 0
        offsets = {}
        for run, elapsed in durations.items():
            offsets[run] = total
            total += elapsed
        return offsets


def split_runs(batches):
    """Start a new line on restart or when the elapsed clock moves backward."""
    start = 0
    for i in range(1, len(batches)):
        before, current = batches[i - 1], batches[i]
        if before.run != current.run or before.elapsed_us > current.elapsed_us:
            yield batches[start:i]
            start = i
    yield batches[start:]


def window_starts(batches, window):
    originals = [batch.originals for batch in batches]
    return [
        bisect_right(originals, count - window, hi=i) - 1
        for i, count in enumerate(originals)
    ]


def count_scale(maximum):
    if maximum >= 1_000_000:
        return 1_000_000, " (millions)"
    if maximum >= 1_000:
        return 1_000, " (thousands)"
    return 1, ""


def time_scale(elapsed_us):
    if elapsed_us >= 7_200_000_000:
        return 3_600_000_000, "hours"
    if elapsed_us >= 120_000_000:
        return 60_000_000, "minutes"
    return 1_000_000, "seconds"


def style_axis(axis):
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#b9c4ce")
    axis.tick_params(color="#8a9aab", labelcolor="#263646")
    axis.grid(alpha=0.65, color="#e5eaf0", linewidth=0.8)
    axis.set_axisbelow(True)


def draw_growth(axis, batches, offsets, target):
    originals = axis.twinx()
    final = batches[-1]
    raw_unit, raw_suffix = count_scale(final.originals)
    full_unit, full_suffix = count_scale(final.full)
    time_unit, time_label = time_scale(
        max(offsets[batch.run] + batch.elapsed_us for batch in batches)
    )
    style_axis(axis)
    for side in ("top", "left", "bottom"):
        originals.spines[side].set_visible(False)
    originals.spines["right"].set_color(ORIGINAL_COLOR)
    originals.tick_params(axis="y", colors=ORIGINAL_COLOR)
    axis.spines["left"].set_color(FULL_COLOR)
    axis.tick_params(axis="y", colors=FULL_COLOR)
    for segment in split_runs(batches):
        x = [(offsets[batch.run] + batch.elapsed_us) / time_unit for batch in segment]
        marker = "." if len(segment) == 1 else None
        axis.plot(x, [batch.full / full_unit for batch in segment],
                  color=FULL_COLOR, linewidth=2, marker=marker)
        originals.plot(x, [batch.originals / raw_unit for batch in segment],
                       color=ORIGINAL_COLOR, linewidth=2, marker=marker)
    for run in sorted({batch.run for batch in batches} - {batches[0].run}):
        axis.axvline(offsets[run] / time_unit, color="#788694", linestyle=":", linewidth=1)
    axis.set_xlim(left=0)
    axis.set_xlabel(f"Elapsed run time ({time_label})")
    axis.set_ylabel("LP-free relations" + full_suffix, color=FULL_COLOR)
    originals.set_ylabel("Originals" + raw_suffix, color=ORIGINAL_COLOR)

    full_max = max(1.0, final.full / full_unit * 1.12)
    axis.set_ylim(0, full_max)
    if final.full and final.originals:
        originals.set_ylim(0, full_max * (final.originals / raw_unit) / (final.full / full_unit))
        axis.set_title("Vertical scales align at the last saved batch", loc="left", fontsize=11)
    else:
        originals.set_ylim(0, max(1.0, final.originals / raw_unit * 1.12))
    if 0 < target / full_unit <= full_max:
        axis.axhline(target / full_unit, color=FULL_COLOR, alpha=0.65,
                     linewidth=1, linestyle="--", label="LP-free target")
        axis.legend(frameon=False, loc="upper left")
    elif target:
        axis.text(0.02, 0.93, f"LP-free target {target:,}",
                  transform=axis.transAxes, color=FULL_COLOR)


def draw_yield(axis, batches, starts, window):
    from matplotlib.ticker import LogLocator, NullFormatter, PercentFormatter

    unit, suffix = count_scale(batches[-1].originals)
    x = [batch.originals / unit for batch in batches]
    yields = []
    for i, start in enumerate(starts):
        if start < 0:
            yields.append(math.nan)
            continue
        new_full = batches[i].full - batches[start].full
        delta = batches[i].originals - batches[start].originals
        yields.append(new_full / delta if new_full else math.nan)
    style_axis(axis)
    axis.set_title(f"LP-free yield over windows of at least {window:,} new originals",
                   loc="left", fontsize=11)
    axis.set_xlabel("Originals collected" + suffix)
    axis.set_ylabel("New LP-free / new originals")
    axis.set_xlim(0, max(1.0, x[-1] * 1.02))
    if any(math.isfinite(value) for value in yields):
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.yaxis.set_minor_formatter(NullFormatter())
        marker = "." if sum(math.isfinite(value) for value in yields) == 1 else None
        axis.plot(x, yields, color=YIELD_COLOR, linewidth=1.85, marker=marker)
    else:
        axis.set_yticks([])
        label = ("Zero LP-free yield in the recorded windows" if max(starts) >= 0
                 else "More saved batches are needed for this window")
        axis.text(0.5, 0.5, label, transform=axis.transAxes, ha="center")


def draw_lengths(axis, batches, starts):
    from matplotlib.ticker import PercentFormatter

    unit, suffix = count_scale(batches[-1].originals)
    groups = (("1", 0, 1), ("2–3", 1, 3), ("4–7", 3, 7), ("8+", 7, 8))
    fractions = [[] for _ in groups]
    for i, start in enumerate(starts):
        current = batches[i]
        before = batches[start] if start >= 0 else current
        new_full = current.full - before.full
        for (_, lo, hi), values in zip(groups, fractions):
            change = sum(current.lengths[lo:hi]) - sum(before.lengths[lo:hi])
            values.append(change / new_full if new_full else math.nan)
    style_axis(axis)
    axis.set_title("Recorded combination lengths", loc="left", fontsize=11)
    axis.set_xlabel("Originals collected" + suffix)
    axis.set_ylabel("Share of new LP-free relations")
    axis.set_ylim(0, 1)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    x = [batch.originals / unit for batch in batches]
    axis.set_xlim(0, max(1.0, x[-1] * 1.02))
    windows = [i for i, value in enumerate(fractions[0]) if math.isfinite(value)]
    colors = ["#89b5cf", "#4d8fa9", "#366e90", "#694b8c"]
    if len(windows) == 1:
        i = windows[0]
        bottom = 0.0
        for (label, _, _), values, color in zip(groups, fractions, colors):
            axis.bar(x[i], values[i], bottom=bottom, width=x[-1] * 0.02,
                     color=color, label=label)
            bottom += values[i]
    elif windows:
        axis.stackplot(x, *fractions, labels=[item[0] for item in groups],
                       colors=colors)
    else:
        axis.text(0.5, 0.5, "Waiting for new LP-free relations within a window",
                  transform=axis.transAxes, ha="center")
    if windows:
        axis.legend(ncol=len(groups), frameon=False, loc="lower right", bbox_to_anchor=(1, 1))


def plot(output, name, context, batches, offsets, window, lengths):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Plotting requires Matplotlib") from error

    starts = window_starts(batches, window)
    snapshot = context["snapshot"]
    target = snapshot["collection_target"] or context["parameters"]["target_relations"]
    panels = 3 if lengths else 2
    fig, axes = plt.subplots(panels, 1, figsize=(9.5, 10.5 if lengths else 7.4),
                             constrained_layout=True, facecolor="white")
    try:
        fig.suptitle(f"{name} relation growth", fontsize=18, weight="bold", color="#192b3a")
        draw_growth(axes[0], batches, offsets, target)
        draw_yield(axes[1], batches, starts, window)
        if lengths:
            draw_lengths(axes[2], batches, starts)
        fig.savefig(output, dpi=160, facecolor="white")
    finally:
        plt.close(fig)


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="output path (default: JOURNAL-stem-growth.png)")
    parser.add_argument("--context", type=positive,
                        help="recorded context ID (default: context with most originals)")
    parser.add_argument("--window", type=positive,
                        help="yield window in originals (default: up to 100,000)")
    parser.add_argument("--lengths", action="store_true",
                        help="also plot the saved combination-length distribution")
    args = parser.parse_args()
    output = args.output or Path(args.journal.stem + "-growth.png")
    if not output.suffix:
        output = output.with_suffix(".png")
    try:
        same_inode = output.exists() and args.journal.exists() and output.samefile(args.journal)
        if same_inode or output.resolve() == args.journal.resolve():
            parser.error("the output must be a different file from the journal")
        journal = GrowthJournal(args.journal)
        try:
            journal.scan()
            contexts = [ctx for ctx in journal.contexts if journal.batches.get(ctx["id"])]
            if args.context is not None:
                contexts = [ctx for ctx in contexts if ctx["id"] == args.context]
            if not contexts:
                raise InvalidJournal("No saved collection batches in the selected journal or context")
            ctx = max(contexts, key=lambda item: item["raw_count"])
            batches = journal.batches[ctx["id"]]
            offsets = journal.run_offsets()
            tail, warning_count = journal.tail, journal.warning_count
            title = args.journal.stem
            if len(journal.contexts) > 1:
                title += f" (context {ctx['id']})"
        finally:
            journal.close()
        window = args.window or max(1, min(100_000, batches[-1].originals // 10))
        plot(output, title, ctx, batches, offsets, window, args.lengths)
    except (InvalidJournal, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"journal-plot-growth: {error}\n")
    print(f"{output} ({len(batches):,} saved batches, context {ctx['id']}, {ctx['bits']} bits)")
    if tail:
        print(f"journal-plot-growth: plotted the complete prefix before {tail}", file=sys.stderr)
    if warning_count:
        print(f"journal-plot-growth: {warning_count:,} journal clock warnings", file=sys.stderr)


if __name__ == "__main__":
    main()
