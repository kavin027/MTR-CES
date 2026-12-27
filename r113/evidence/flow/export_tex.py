"""Write the Table 13 body to a specified directory."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = dict(zip('BANKING77 HWU64 SNIPS QIC Curekart SOFMattress MICCS ACID Average'.split(),
                 'BANK HWU SNIPS QIC Cure SOF MICCS ACID Average'.split(), strict=True))
PANELS = {'RN': r'(a) CES minus nearest selection ($R-N$)',
          'RF': r'(b) CES minus Frank--Wolfe selection ($R-F$)'}


def cell(value, avg):
    number = Decimal(value).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    text = str(number) if number else '0.00'
    if avg:
        text = r'\mathbf{' + text + '}'
    return '$' + text + '$'


def export(out):
    with (HERE / 'table13.csv').open(encoding='utf-8', newline='') as file:
        rows = {(r['dataset'], r['setting'], r['pair']): r for r in csv.DictReader(file)}
    assert len(rows) == 36
    lines = []
    for pair, title in PANELS.items():
        if lines:
            lines.append(r'\midrule')
        lines.append(r'\multicolumn{9}{@{}l}{\emph{' + title + r'}}\\')
        for task, name in NAMES.items():
            avg = task == 'Average'
            if avg:
                lines.append(r'\cmidrule{1-9}')
            values = [r'\textbf{Average}' if avg else name]
            for setting in ('full', 'cap10'):
                row = rows[task, setting, pair]
                values.extend(cell(row[k], avg) for k in ('P_pp', 'Q_pp', 'U_pp', 'I_pp'))
            lines.append(' & '.join(values) + r'\\')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'flowrows.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    export(parser.parse_args().output_dir)
