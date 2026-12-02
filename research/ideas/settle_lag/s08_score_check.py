"""s08: does Polymarket's own score feed (Gamma event score / period) agree with how the market settled?

If the feed is used to pick the side to buy after the game, a disagreement = a lost position.
Output data/score_check.parquet and printed counts.
"""
import json, glob
import pandas as pd

rows = []
for fn in sorted(glob.glob('cache/gamma/*.json')):
    for e in json.load(open(fn)):
        ms = e.get('markets') or []
        win = None
        for m in ms:
            px = json.loads(m.get('outcomePrices') or '[]')
            if px and float(px[0]) == 1:
                win = m.get('groupItemTitle')
        rows.append(dict(event_id=e['id'], title=e.get('title', ''), slug=e.get('slug'), score=e.get('score'),
                         period=e.get('period'), fin=e.get('finishedTimestamp'), win=win,
                         groups=[m.get('groupItemTitle') or '' for m in ms]))
d = pd.DataFrame(rows)


def pred(r):
    s = r.score
    if not isinstance(s, str) or '-' not in s:
        return None
    try:
        a, b = [int(x) for x in s.split('-')[:2]]
    except ValueError:
        return 'bad'
    if a == b:
        return 'draw'
    t = r.title
    gs = [g for g in r.groups if g and not g.startswith('Draw')]
    gs = sorted(gs, key=lambda g: t.find(g) if t.find(g) >= 0 else 999)
    return gs[0] if a > b else gs[-1]


d['pred'] = d.apply(pred, axis=1)
d['winn'] = d.win.where(~d.win.fillna('').str.startswith('Draw'), 'draw')
has = d.pred.notna() & (d.pred != 'bad')
d['agree'] = d.pred == d.winn
print('events', len(d), 'with score', int(has.sum()), 'with finishedTimestamp', int(d.fin.notna().sum()))
print('agree', round(d[has].agree.mean(), 4), 'disagree n', int((~d[has].agree).sum()))
print('periods (with score):', d[has].period.value_counts().to_dict())
print('periods of disagreements:', d[has & ~d.agree].period.value_counts().to_dict())
x = d[has & ~d.agree]
print('disagree WITH finishedTimestamp:', int(x.fin.notna().sum()))
print(x[['event_id', 'slug', 'score', 'period', 'fin', 'winn', 'pred']].head(40).to_string())
d.to_parquet('data/score_check.parquet')
