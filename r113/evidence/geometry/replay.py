"""Check the geometric summaries and the joint, text-free decision counts."""
from pathlib import Path
from math import isclose
import csv

root = Path(__file__).resolve().parent
assert __debug__, "Keep assertions enabled."

def rows(name):
    with (root / (name + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def panel(row):
    task = next(row[k] for k in ('task','catalog','study','panel') if k in row)
    return ('MICCS' if task == 'MICCS' else 'Six', row.get('budget', row.get('setting')))

def group(file, key):
    return [r for r in rows(file) if panel(r) == key]

def one(file, key):
    row, = group(file, key)
    return row

def ints(row, fields):
    return tuple(int(row[k]) for k in fields.split())

def total(group, field):
    return sum(int(r[field]) for r in group)

def ratio(group, field, base):
    return 100*sum(float(r[field]) for r in group)/sum(float(r[base]) for r in group)

def agree(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-8,rel_tol=0), (a,b)

def count(patterns, **expected):
    return sum(int(t['n']) for t in patterns if all(int(t[k])==v for k,v in expected.items()))

records = rows('patterns')
for t in records:
    d,ow,cw,same,u,v,reach,ok = ints(t, 'differing_intents original_winner_differs final_winner_differs same_C initial_hit C_hit rival_reaches_initial scan_pass')
    assert d >= max(ow,cw) and int(t['n']) > 0
    if same:
        assert ow == cw and u == v
    else:
        assert d and cw and not ow and reach and not (u and v)
    assert not ok or (same and not reach)

expected = [
    (5421,645,4776,4455,319,2,5305,5299,5408),
    (5421,876,4545,4356,187,2,5419,5327,5404),
    (8800,4234,4566,4139,425,2,8797,8155,8738),
    (8800,5453,3347,3126,220,1,8799,8266,8690)]
checks = rows('decision-check')
assert [panel(t) for t in checks] == [(p,b) for p in ('Six','MICCS') for b in ('full','cap10')]
for t, target in zip(checks,expected,strict=True):
    key = panel(t)
    pat = group('patterns',key)
    n = total(pat,'n')
    ids = sum(int(r['n'])*int(r['differing_intents']) for r in pat)
    no = count(pat,differing_intents=0)
    only_losing = count(pat,same_C=1,original_winner_differs=0)-no
    also_winner = count(pat,same_C=1,original_winner_differs=1)
    flips = count(pat,same_C=0)
    fixes = count(pat,initial_hit=0,C_hit=1)
    lost = count(pat,initial_hit=1,C_hit=0)
    w2w = count(pat,initial_hit=0,C_hit=0,same_C=0)
    assert flips == fixes+lost+w2w and n-no == only_losing+also_winner+flips
    assert ints(t,'different_third decisions any_third_differs only_nonwinners_differ same_winner_different_third changed_intent fixes_by_C losses_by_C switched_between_errors different_vs_A different_vs_Exact') == (
        ids,n,n-no,only_losing,also_winner,flips,fixes,lost,w2w,count(pat,initial_same_A=0),count(pat,initial_same_Exact=0))

    # Independent gain summaries are pooled across classes, never joined by position.
    sums = group('miss-sums',key)
    ret = one('retention',key)
    assert total(sums,'different') == ids == int(ret['misses'])
    assert total(sums,'eligible') == int(ret['valid'])
    assert total(sums,'all_pairs') == int(t['request_intent_pairs'])
    seq = [ratio(sums, s+'_sum', 'different') for s in ('angle','sequential','joint')]
    for a,b in zip(seq,['mean_bound_pct','mean_sequential_pct','mean_joint_pct']):
        agree(a,t[b])
    assert seq[0] <= seq[1] <= seq[2] <= 100
    agree(seq[2],ret['miss_mean'])

    tests = one('tests',key)
    cert = count(pat,scan_pass=1)
    assert ints(tests,'n scan_pass C_diff passed_C_diff passed_Exact_diff') == (
        n,cert,flips,0,count(pat,scan_pass=1,initial_same_Exact=0))
    floor = group('floor',key)
    assert not any(int(v['pass_bound']) and not int(v['same']) for v in floor)
    angle = sum(int(v['count']) for v in floor if int(v['pass_bound']))
    assert (n,no,n-no,only_losing,also_winner,flips,cert,angle,int(tests['retrospective_pass'])) == target
    limits = one('limits',key)
    assert ints(limits,'actual_fixes actual_losses wrong_switch') == (fixes,lost,w2w)
    assert sum(int(limits[k]) for k in ('ref_possible','V_possible')) == count(pat,rival_reaches_initial=1)
    guards = {v['scan']:v for v in group('guards',key)}
    assert int(guards['pass']['n']) == cert
    assert int(guards['fail_plain_diff']['n']) == flips
    assert int(guards['fail_plain_same']['n']) + flips == count(pat,rival_reaches_initial=1)
    assert int(guards['fail_guard_diff']['n']) == 0
    passes = {p['bound']:p for p in group('passes',key)}
    for v in passes.values():
        x,y,z,tie = ints(v,'both only_summary only_scan neither')
        assert x+y == int(v['pass']) and x+z == cert and x+y+z+tie == n
    pool = one('pools',key)
    types = {r['subset']:r for r in group('unique',key)}
    assert int(pool['sides']) == int(types['one']['n'])
    assert int(pool['n']) == sum(int(types[k]['n']) for k in ('one','many'))
    assert sum(int(v['different']) for v in types.values()) == ids
    a = group('anchor-fourth',key)
    first = [ratio(a,k,'active') for k in ('beta_sum','edge_sum','ces_sum')]
    first.append(ratio(a,'C_A_gap','CES_A_gap'))
    fourth = [ratio(a,k,'positive') for k in ('kappa4_sum','line4_sum')]
    assert first[0] <= first[1] <= first[2] <= 100 and fourth[0] <= fourth[1] <= 100
    print(key,'Table 14',target[:6],'Fig. 4',*[f'{v:.2f}' for v in seq], 'Second and fourth vertices',total(a,'active'),
          *[f'{v:.2f}' for v in first],total(a,'positive'),*[f'{v:.2f}' for v in fourth],total(a,'loose'))

assert total(checks,'different_third') == 43329 and total(checks,'request_intent_pairs') == 957478
assert total(rows('miss-sums'),'false_bound') == 30596
assert total(records,'n') == 28442 and count(records,same_C=1)==28435
assert count(records,rival_reaches_initial=1)==8
assert count(records,scan_pass=1,initial_hit=0)==7389
assert count(records,scan_pass=1,initial_same_A=0)==141
assert count(records,scan_pass=1,initial_same_Exact=0)==366
assert count(records,scan_pass=1)-count(records,scan_pass=1,differing_intents=0)==17113
assert count(records,C_same_A=0)==142 and count(records,C_hit=0,A_hit=1)==74
assert count(records,C_hit=1,A_hit=0)==31 and count(records,same_C=0,initial_same_A=1)==1
assert count(records,initial_same_A=0)==147 and count(records,initial_same_Exact=0)==372
assert [total(rows('pools'),k) for k in ('n','candidates','original','half','sides')]==[954478,54831035,4279,43222,555299]
assert [sum(int(r['pass']) for r in rows('passes') if r['bound']==k) for k in ('original','half','sharp')]==[10782,20543,27909]
assert [total(rows('anchor-fourth'),k) for k in ('active','available','positive','loose')]==[957021,956582,948092,1200]
assert [total(rows('limits'),k) for k in ('ref_possible','losses_max')]==[6,1]
for e in rows('examples'):
    a,b,c,d = [float(e[s])*1000 for s in ('initial_winner','initial_rival','final_winner_distance','final_rival_distance')]
    assert a<b and d<a and (c<d)==bool(int(e['same']))
    agree(d-c, (b-a)-((b-d)-(a-c)))
    print('MICCS Full',e['row'], 'initial margin, winner gain, rival gain, new margin',*[f'{x:.3f}' for x in (b-a,a-c,b-d,d-c)])
print('PASS 43,329 changed indices in 17,234 decisions = 16,076 + 1,151 + 7. Scan passed 28,320 times with zero label differences against C.')
