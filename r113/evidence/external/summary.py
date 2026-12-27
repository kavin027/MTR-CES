"""Section 5.1 from the released counts and unrounded P95 measurements."""
from pathlib import Path
from csv import DictReader
from statistics import median

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT/name).open(encoding='utf-8', newline='') as f:
        return list(DictReader(f))

rows = read('table5.csv')
ci = {(r['budget'],r['task'],r['vs']): float(r['lo']) for r in read('systems.csv')}
methods = ('SCA','InCA','DLNR')
positive = 0
for setting in ('full','cap10'):
    sample = [r for r in rows if r['setting']==setting]
    catalogs = sorted({r['catalog'] for r in sample})
    assert len(catalogs)==6 and len(sample)==24
    x = {(r['catalog'],r['system']):r for r in sample}
    def count(c,m):
        return int(x[c,m]['correct'])
    def lat(c,m):
        return float(x[c,m]['p95_detail'])
    for c in catalogs:
        assert len({int(x[c,m]['n']) for m in ('RT',*methods)})==1
    total = sum(int(x[c,'RT']['n']) for c in catalogs)
    rt = sum(count(c,'RT') for c in catalogs)
    assert total==5421
    print(f'{setting}    MTR-CES {rt}/{total}   {100*rt/total:.2f}%')
    for m in methods:
        lead = rt-sum(count(c,m) for c in catalogs)
        reductions = [100*(1-lat(c,'RT')/lat(c,m)) for c in catalogs]
        print(f'  vs {m:<5} correct {lead:+d}   accuracy {100*lead/total:+.2f} pp   median P95 reduction {median(reductions):.1f}%')
    best = {c:max(methods,key=lambda m:count(c,m)) for c in catalogs}
    wins = [c for c in catalogs if count(c,'RT')>count(c,best[c])]
    faster = [c for c in catalogs if lat(c,'RT')<min(lat(c,m) for m in methods)]
    print('  Accuracy and latency leads',sorted(set(wins)&set(faster)))
    print('  Lowest recorded P95',len(faster),'of',len(catalogs))
    for c in catalogs:
        if c not in wins:
            gap = 100*(count(c,best[c])-count(c,'RT'))/int(x[c,'RT']['n'])
            print(f'  {c}: {best[c]} ahead by {gap:.2f} pp')
    positive += sum(ci[setting,c,best[c]]>0 for c in wins)
print('Observed accuracy leads over the strongest external score with pointwise CI above zero',positive)
