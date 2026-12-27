"""Regenerate Figure 3 from the checked public aggregates."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
NAMES = dict(zip('BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID Average'.split(),
                 'BANK HWU SNIPS QIC Cure SOF MICCS ACID Average'.split(), strict=True))
STYLES = [('full', 'Full', -0.171, '#006994', 'o'),
          ('cap10', 'Cap-10', 0.171, '#b74608', 's')]
INK = '#162e40'
GRID = '#d6e0e5'
RULE = '#8799a4'


def lookup(name):
    with (HERE / name).open(encoding='utf-8', newline='') as file:
        return {(r['dataset'], r['setting'], r['pair']): r for r in csv.DictReader(file)}


def render(out):
    values, counts = lookup('table13.csv'), lookup('counts.csv')
    assert len(values) == 36 and len(counts) == 32
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'axes.unicode_minus': True,
                         'text.color': INK, 'xtick.color': INK})
    fig = plt.figure(figsize=(8.25, 4.15))
    bottom, height = .103, .762
    xfirst, span, gap = .114, .428, .025
    top = bottom + height
    width = .262

    def rule(y, start=.007, end=.993, color=RULE, weight=.72):
        fig.add_artist(Line2D([start, end], [y, y], transform=fig.transFigure,
                              color=color, lw=weight, zorder=0))

    def y_at(i):
        return top - (i + .5) * height / 9

    fig.text(.01, top + .028, 'Dataset', weight='bold', va='center')
    for i, name in enumerate(NAMES.values()):
        fig.text(.01, y_at(i), name, va='center', weight='bold' if i == 8 else 'normal')
    for i in range(10):
        strong = i in (0, 8, 9)
        rule(top - i * height / 9, color=RULE if strong else GRID, weight=.8 if strong else .48)

    for j, (pair, title) in enumerate([('RN', '(a) Nearest selection'),
                                      ('RF', '(b) Frank–Wolfe selection')]):
        left = xfirst + j * (span + gap)
        xaxis = left + span - width
        fig.text(left + span / 2, .968, title, fontsize=11.4, weight='bold',
                 ha='center', va='center')
        rule(.936, start=left, end=left + span, color=RULE)
        axis = fig.add_axes([xaxis, bottom, width, height], facecolor='none')
        axis.set(xlim=(-3.05, 6.05), ylim=(8.5, -.5), yticks=[], xticks=range(-3, 7))
        axis.tick_params(axis='x', length=0, labelsize=9.4, pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for tick in range(-3, 7):
            axis.axvline(tick, lw=.9 if tick == 0 else .48,
                         color='#586f7c' if tick == 0 else GRID, zorder=0)
        fig.text(xaxis + width / 2, top + .028, f'Loss rate {pair[1]} − CES (pp)',
                 va='center', ha='center', weight='bold', fontsize=9.9)
        for k, (setting, label, offset, color, marker) in enumerate(STYLES):
            xtext = left + (.061 if k == 0 else .148)
            xmark = left + (.005 if k == 0 else .075)
            fig.add_artist(Line2D([xmark], [top + .028], transform=fig.transFigure,
                                  color=color, marker=marker, markersize=5.3, ls='none'))
            fig.text(xmark + .011, top + .028, label, va='center', color=color,
                     weight='bold', fontsize=9.7)
            for i, name in enumerate(NAMES):
                key = name, setting, pair
                row = values[key]
                mean = name == 'Average'
                if not mean:
                    denominator = int(counts[key]['n11'])
                    assert denominator > 0
                    fig.text(xtext, y_at(i), f'{denominator:,}', color=color,
                             ha='right', va='center', fontsize=9.7)
                point, lo, hi = [float(row[a]) for a in ('loss_gap', 'lo', 'hi')]
                assert -3 < lo <= point <= hi < 6
                y = i + offset
                axis.plot([lo, hi], [y, y], color=color, lw=1.65 if mean else 1.15,
                          solid_capstyle='butt', zorder=2)
                if hi > lo:
                    axis.vlines([lo, hi], y - .071, y + .071, color=color, lw=.92, zorder=2)
                axis.plot(point, y, color=color, marker=marker, ls='none', zorder=3,
                          markersize=6.1 if mean else 5.2, markeredgecolor='white', markeredgewidth=.46)
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / 'flow.pdf', metadata={'CreationDate': None,
                'Title': 'Loss rates among shared correct edge predictions'})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', nargs='?', type=Path, default=HERE)
    render(parser.parse_args().output_dir)
