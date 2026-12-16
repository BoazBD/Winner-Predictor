"""Website for the Winner models' paper trading on Polymarket (data written by lambdas/predict_winner_model)."""
import hashlib
import logging
import os
import re
from datetime import datetime, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from flask import Flask, Response, redirect, render_template, request, url_for

from cache import get_cache, load

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)
load()   # load before serving: a cold start then answers with real data instead of the loading page

# Models shown on the site (slack_v1 and oddsflow_v1 still run in the Lambda but are not shown since 2026-12-15).
# Order fixes each model's chart colour (series-1..3).
MODELS = {
    'value_v1': dict(
        label='Value model', label_he='מודל ערך', picks='profitable_games',
        short="Finds odds that are more generous than they should be, by correcting Winner's known pricing habits.",
        short_he='מוצא יחסים נדיבים מדי, בעזרת תיקון של הרגלי התמחור הידועים של ווינר.',
        description="Corrects Winner's favourite–longshot bias and price rounding, and predicts where Winner's odds "
                    "will move before kickoff.",
        description_he="מתקן את ההטיה של Winner לטובת אנדרדוגים ואת עיגול היחסים, וחוזה לאן יזוזו היחסים עד תחילת המשחק."),
    'move_v1': dict(
        label='Winner-move model', label_he='מודל תזוזת Winner', picks=None,
        short="Follows sharp moves in Winner's odds before Polymarket catches up.",
        short_he='עוקב אחרי תזוזות חדות ביחסים של ווינר לפני שפולימרקט מדביק אותן.',
        description="Buys on Polymarket when Winner's probability for an outcome rose by 3+ points in 6 hours and "
                    "Polymarket has not followed (moved ≤ 1 point).",
        description_he="קונה בפולימרקט כשההסתברות של Winner לתוצאה עלתה ב-3 נקודות או יותר ב-6 שעות ופולימרקט עוד לא הגיב (זז נקודה אחת לכל היותר)."),
    'longshot_v1': dict(
        label='Longshot seller', label_he='מוכר אנדרדוגים', picks=None,
        short='Bets against big outsiders that the market rates too highly.',
        short_he='מהמר נגד אנדרדוגים גדולים שהשוק מעריך יותר מדי.',
        description="Bets against longshots: for every outcome priced 2–10¢ within 12 hours of kickoff it rests a "
                    "limit order to buy the \"No\" share (no fee). Only orders that a real Polymarket trade went "
                    "through count as bets; the rest are cancelled at kickoff. \"Not X\" wins unless X happens.",
        description_he="מהמר נגד אנדרדוגים: לכל תוצאה שמחירה 2–10 סנט ב-12 השעות שלפני המשחק מוצבת פקודת לימיט לקניית "
                       "מניית ה-\"לא\" (ללא עמלה). רק פקודות שעסקה אמיתית בפולימרקט עברה דרכן נספרות; השאר מבוטלות "
                       "בשריקת הפתיחה. \"לא X\" זוכה אלא אם X קורה."),
}
EV_OPTIONS = [None, 0.03, 0.04, 0.05, 0.07, 0.10, 0.15]
# Public address, for canonical links, the sitemap and social previews (set SITE_URL when a custom domain is added).
SITE_URL = os.environ.get('SITE_URL', 'https://winner-site-dypbatdkoq-uc.a.run.app').rstrip('/')
ISRAEL_TZ = ZoneInfo('Asia/Jerusalem')

# Search-result title and description of each page (the game page builds its own from the teams).
SEO = {
    'en': dict(
        dashboard=('AI Football Predictions & Value Bets: Machine Learning Models Live',
                   'Machine learning football (soccer) betting models finding value bets on Polymarket in real time: '
                   'three AI models, live profit and ROI, every bet public.'),
        games=("Today's Football Predictions: AI Value Bets, Odds & Win Chances",
               "AI football predictions for today's soccer games: Winner odds, machine learning win / draw / loss "
               'probabilities and value bets. Updated every 3 hours.'),
        sweep=('Polymarket Trading Bot: AI That Buys Panic Sales for Profit',
               'An automated Polymarket trading bot that catches panic sales in football (soccer) markets in real time and '
               'sells them back for profit. Every trade tracked live.'),
        cs=('Counter-Strike Trading Bot on Polymarket: Catching CS2 Panic Sales',
            'A Polymarket trading bot for Counter-Strike (CS2) esports matches: it catches panic sales before the match '
            'and sells them back when the price recovers. Paper trading at real prices, every trade tracked live.'),
        live=('AI Trading Bot With Real Money on Polymarket: Live Profit',
              'Watch an AI betting bot trade real money on Polymarket football in real time: open orders, every trade, '
              'profit and loss, updated every minute.'),
        insider=('Insider follower: copying wallets that see cancellations coming on Polymarket',
                 'A live paper-trading bot that copies a few Polymarket wallets with a strong record of betting the draw '
                 'or against a team shortly before a game is postponed or cancelled: every copy, price and result.'),
        about=('How Our AI Football Betting Models Work: Machine Learning & Value Bets',
               'How the machine learning betting models work: Winner odds data, Polymarket prices, value bet rules, '
               'expected value, and how every bet and its profit is tracked.')),
    'he': dict(
        dashboard=('תחזיות כדורגל AI והימורי ערך: מודלים של למידת מכונה',
                   'מודלים של למידת מכונה להימורי כדורגל שמוצאים הימורי ערך מול יחסי ווינר ופולימרקט בזמן אמת. '
                   'שלושה מודלים של AI, רווח ותשואה חיים, וכל הימור גלוי. מתעדכן כל 3 שעות.'),
        games=('תחזיות כדורגל להיום: יחסי ווינר, הימורי ערך ו-AI',
               'תחזיות AI למשחקי הכדורגל של היום: יחסי ווינר, הסתברויות ניצחון / תיקו / הפסד של למידת מכונה '
               'והימורי ערך לפי תוחלת רווח. מתעדכן כל 3 שעות.'),
        sweep=('בוט מסחר בפולימרקט: AI שקונה מכירות פאניקה ברווח',
               'בוט מסחר אוטומטי בפולימרקט שתופס מכירות פאניקה בשווקי כדורגל בזמן אמת ומוכר אותן חזרה ברווח. '
               'כל עסקה, תשואה ורווח במעקב חי.'),
        cs=('בוט מסחר קאונטר-סטרייק בפולימרקט: תופס מכירות פאניקה ב-CS2',
            'בוט מסחר בפולימרקט למשחקי קאונטר-סטרייק (CS2): תופס מכירות פאניקה לפני המשחק ומוכר כשהמחיר חוזר. '
            'מסחר מדומה במחירים אמיתיים, כל עסקה במעקב חי.'),
        live=('בוט AI שסוחר בכסף אמיתי בפולימרקט: רווח בזמן אמת',
              'צפו בבוט הימורים מבוסס AI שסוחר בכסף אמיתי על כדורגל בפולימרקט בזמן אמת: פקודות פתוחות, כל עסקה, '
              'רווח והפסד, מתעדכן כל דקה.'),
        insider=('עוקב מקורבים: מעתיק ארנקים שרואים ביטולים מראש בפולימרקט',
                 'בוט מסחר מדומה שמעתיק כמה ארנקים בפולימרקט עם רקורד חזק של הימור על תיקו או נגד קבוצה זמן קצר לפני '
                 'שמשחק נדחה או מבוטל: כל העתקה, מחיר ותוצאה.'),
        about=('איך מודלי ה-AI עובדים: למידת מכונה והימורי ערך',
               'איך מודלי ההימורים של למידת מכונה עובדים: נתוני יחסי ווינר, מחירי פולימרקט, כללי הימורי ערך, '
               'תוחלת רווח, ואיך כל הימור והרווח שלו נמדדים.')),
}

HEBREW = re.compile('[֐-׿]')
OUTCOMES = {'Home Win': 0, 'Draw': 1, 'Away Win': 2}

TEXT = {
    'en': dict(dashboard='Dashboard', games='Games', about='About', sweep='Panic catcher', cs='Counter-Strike', live='Real money', news='Insider follower', title='AI football predictions and value bets',
               subtitle="Every 3 hours each model scores the open Winner games that are also on Polymarket. When a "
                        "model's probability beats the Polymarket price (taker fee included) by 3%, the outcome is "
                        "bought for 1 unit. Simulation only, no real money is bet.",
               compare='Models compared', model='Model', bets='Bets', settled='Settled', won='Won', pnl='P&L',
               roi='ROI', clv='Avg CLV', open='Open', awaiting='Awaiting result', history='Settled bets',
               cum='Cumulative P&L (units)', min_ev='Min EV', all='All', kickoff='Kickoff', match='Match',
               pick='Pick', winner='Winner', poly='Polymarket', p='Model', ev='EV', bought='Bought', result='Result',
               running='Running', none_open='No open bets.', none_settled='No settled bets yet.',
               winner_picks='Picks at Winner odds', void='Void', draw='Draw', updated='Updated',
               clv_help="Closing-line value: the Polymarket price at kickoff vs what the bet cost. Above 0 over many "
                        "bets means the bets beat the market, and it shows long before profit does.",
               win_rate='Win rate', avg_odds='Avg odds', table='Table'),
    'he': dict(dashboard='לוח בקרה', games='משחקים', about='אודות', sweep='תופס פאניקה', cs='קאונטר-סטרייק', live='כסף אמיתי', news='עוקב מקורבים', title='תחזיות כדורגל AI והימורי ערך',
               subtitle='כל 3 שעות כל מודל מעריך את משחקי Winner הפתוחים שקיימים גם בפולימרקט. כשההסתברות של המודל '
                        'עולה על מחיר פולימרקט (כולל עמלה) ב-3%, התוצאה "נקנית" ביחידה אחת. סימולציה בלבד, ללא כסף אמיתי.',
               compare='השוואת מודלים', model='מודל', bets='הימורים', settled='הוכרעו', won='זכו', pnl='רווח/הפסד',
               roi='תשואה', clv='CLV ממוצע', open='פתוחים', awaiting='ממתינים לתוצאה', history='הימורים שהוכרעו',
               cum='רווח/הפסד מצטבר (יחידות)', min_ev='EV מינימלי', all='הכל', kickoff='שעת פתיחה', match='משחק',
               pick='בחירה', winner='Winner', poly='פולימרקט', p='מודל', ev='EV', bought='נקנה', result='תוצאה',
               running='מצטבר', none_open='אין הימורים פתוחים.', none_settled='אין עדיין הימורים שהוכרעו.',
               winner_picks='בחירות ביחסי Winner', void='בוטל', draw='תיקו', updated='עודכן',
               clv_help='CLV: מחיר פולימרקט בשריקת הפתיחה לעומת מחיר הקנייה. מעל 0 לאורך הרבה הימורים = ניצחון על השוק.',
               win_rate='אחוז זכייה', avg_odds='יחס ממוצע', table='טבלה'),
}


@app.before_request
def one_url_per_page():
    """Each page has exactly one address per language: '/x' (English, the default) and '/x?lang=he' (Hebrew). Variants
    that only repeat the default (?lang=en, ?lang=hebrew, empty filters) are redirected permanently, so search engines
    see no duplicates ("Alternate page with proper canonical tag" in Search Console).
    The bare Cloud Run address (*.run.app) is sent to the real domain; requests that come through Cloudflare (CF-Ray
    header) are never redirected, whatever Host they carry, so the domain itself can't loop."""
    if request.host.endswith('.run.app') and 'CF-Ray' not in request.headers and request.path != '/health' \
            and not SITE_URL.endswith('.run.app'):
        return redirect(SITE_URL + request.full_path.rstrip('?'), code=301)
    args = request.args.to_dict()
    clean = {k: v for k, v in args.items() if v not in ('', None)}
    lang = clean.pop('lang', None)
    if lang in ('he', 'hebrew'):
        clean['lang'] = 'he'
    if clean != args:
        return redirect(request.path + (f"?{urlencode(clean)}" if clean else ''), code=301)


def _lang():
    return 'he' if request.args.get('lang') in ('he', 'hebrew') else 'en'


def tr(en, he):
    """Page text in the current language: {{ tr('English', 'עברית') }} in templates."""
    return he if _lang() == 'he' else en


def _name(hebrew, english, lang, names):
    """Display name: Hebrew as listed on Winner, or English (stored translation, else the name Polymarket uses)."""
    if lang == 'he':
        return hebrew or english or ''
    if english and not HEBREW.search(english):
        return english
    return names.get(hebrew) or english or hebrew or ''


def _float(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _row(p, lang, names):
    """One bet / pick in a common shape for the tables (paper bets, model picks and value-model picks)."""
    home = _name(p.get('home_team'), p.get('english_home_team'), lang, names)
    away = _name(p.get('away_team'), p.get('english_away_team'), lang, names)
    if lang == 'en' and ' vs. ' in (p.get('poly_title') or '') and HEBREW.search(home + away):
        home, away = p['poly_title'].split(' vs. ', 1)          # paper bets keep Polymarket's English title
    outcome = p.get('outcome', OUTCOMES.get(p.get('prediction')))
    flagged = p.get('flagged_at') or p.get('picked_at')
    if isinstance(flagged, str):
        try:
            flagged = datetime.fromisoformat(flagged[:16].replace('T', ' '))
        except ValueError:
            flagged = None
    pick = TEXT[lang]['draw'] if outcome == 1 else (home if outcome == 0 else away)
    if p.get('bet_no'):                                         # a bet against the outcome (longshot_v1)
        pick = f"{'לא' if lang == 'he' else 'Not'} {pick}"
    return dict(
        id=p.get('doc_id'), kickoff=p['match_time'], home=home, away=away,
        league=_name(p.get('league'), p.get('english_league'), lang, names), pick=pick,
        winner_odds=_float(p.get('winner_odds') or p.get('pick_odds')), poly_odds=_float(p.get('poly_odds')),
        poly_ask=_float(p.get('poly_ask')),
        poly_url=f"https://polymarket.com/event/{p['poly_slug']}" if p.get('poly_slug') else None,
        p_model=_float(p.get('p_model') or p.get('confidence')), ev=_float(p.get('ev', p.get('expected_value'))),
        bought=flagged, status=p.get('status') or 'pending', won=bool(p.get('prediction_result')),
        score=(f"{int(p['home_score'])}–{int(p['away_score'])}"
               if p.get('home_score') is not None and p.get('away_score') is not None else ''),
        profit=_float(p.get('profit')), clv=_float(p.get('clv')), odds=_float(p.get('pick_odds')))


def _summary(rows):
    """Split rows into open / awaiting / settled (newest first, with running P&L) and compute their stats."""
    now = datetime.now()
    settled = sorted((r for r in rows if r['status'] in ('completed', 'void')), key=lambda r: (r['kickoff'], r['id'] or ''))
    run = 0.0
    for r in settled:
        if r['profit'] is None:
            r['profit'] = 0.0 if r['status'] == 'void' else ((r['odds'] or 0) - 1 if r['won'] else -1.0)
        run += r['profit']
        r['running'] = run
    done = [r for r in settled if r['status'] == 'completed']
    n, clv = len(done), [r['clv'] for r in done if r['clv'] is not None]
    pending = [r for r in rows if r['status'] not in ('completed', 'void')]
    return dict(
        open=sorted((r for r in pending if r['kickoff'] > now), key=lambda r: r['kickoff']),
        awaiting=sorted((r for r in pending if r['kickoff'] <= now), key=lambda r: r['kickoff'], reverse=True),
        settled=settled[::-1],
        stats=dict(bets=len(rows), settled=n, won=sum(r['won'] for r in done), pnl=run,
                   roi=100 * run / n if n else None, clv=100 * sum(clv) / len(clv) if clv else None,
                   win_rate=100 * sum(r['won'] for r in done) / n if n else None,
                   avg_odds=sum(r['odds'] or 0 for r in done) / n if n else None,
                   open=sum(1 for r in pending if r['kickoff'] > now)))


def _min_ev():
    v = request.args.get('ev', request.args.get('ev_threshold'), type=float)
    return v if v in EV_OPTIONS else None


@app.route('/')
def dashboard():
    cache = get_cache()
    if not cache.ready:
        return _loading()
    lang, min_ev = _lang(), _min_ev()
    model = request.args.get('model') or request.args.get('model_type')
    if model and model not in MODELS:   # a model no longer shown (slack_v1, oddsflow_v1): one address, the plain dashboard
        return redirect(url_for('dashboard', **({'lang': 'he'} if lang == 'he' else {})), code=301)
    model = model or 'value_v1'
    names = cache.get('team_names', {})
    paper = [_row(p, lang, names) | dict(model=p.get('model_name')) for p in cache.get('paper_bets', [])]

    overview, chart = [], []
    for i, key in enumerate(MODELS):
        s = _summary([r for r in paper if r['model'] == key])
        overview.append(dict(key=key, label=MODELS[key]['label_he' if lang == 'he' else 'label'], slot=i + 1,
                             short=MODELS[key]['short_he' if lang == 'he' else 'short'], **s['stats']))
        points = [dict(x=r['kickoff'].strftime('%Y-%m-%dT%H:%M'), y=round(r['running'], 3)) for r in s['settled'][::-1]]
        chart.append(dict(key=key, label=MODELS[key]['label_he' if lang == 'he' else 'label'], slot=i + 1, points=points))

    rows = [r for r in paper if r['model'] == model and (min_ev is None or (r['ev'] is not None and r['ev'] >= min_ev))]
    last = max((p.get('prediction_timestamp') for p in cache.get('all_predictions', [])
                if isinstance(p.get('prediction_timestamp'), datetime)), default=None)
    sel = _summary(rows)
    per_page = 25
    pages = max(1, -(-len(sel['settled']) // per_page))
    page_no = max(1, min(request.args.get('page', 1, type=int), pages))
    return render_template('dashboard.html', t=TEXT[lang], lang=lang, models=MODELS, model=model, overview=overview,
                           chart=chart, sel=sel, settled=sel['settled'][(page_no - 1) * per_page: page_no * per_page],
                           page_no=page_no, pages=pages, per_page=per_page, updated=last, page='dashboard',
                           ev_options=EV_OPTIONS, min_ev=min_ev)


def _view(g, lang, names):
    return dict(id=g.get('id'), kickoff=g['match_time'], league_key=g.get('league'),
                league=_name(g.get('league'), g.get('english_league'), lang, names),
                home=_name(g.get('home_team'), g.get('english_home_team'), lang, names),
                away=_name(g.get('away_team'), g.get('english_away_team'), lang, names),
                odds=[(g.get('odds') or {}).get(k) for k in ('home', 'draw', 'away')],
                prob=[g.get(f'{k}_prob') for k in ('home_win', 'draw', 'away_win')],
                ev=[g.get(f'{k}_ev') for k in ('home_win', 'draw', 'away_win')],
                picked=[s in (g.get('flagged_sides') or []) for s in (0, 1, 2)],
                history=sorted(g.get('history') or [], key=lambda h: h.get('ts', ''), reverse=True))


def _loading():
    """Data not loaded yet (cold start): 503 + Retry-After so search engines come back instead of indexing it."""
    return render_template('loading.html'), 503, {'Retry-After': '30'}


@app.route('/game/<game_id>')
def game(game_id):
    cache = get_cache()
    if not cache.ready:
        return _loading()
    lang, names = _lang(), cache.get('team_names', {})
    from db import get_prediction
    items = cache.get('all_predictions', [])
    raw = get_prediction(game_id) if any(p.get('id') == game_id for p in items) else None   # history: one read
    finished = raw is None
    if finished:                        # kicked off: the last prediction lives on in game_archive (with the score)
        raw = _archived(game_id)
    g = _view(raw, lang, names) if raw else None
    if g and finished:
        a, b = raw.get('home_score'), raw.get('away_score')
        if a is not None and b is not None:
            a, b = int(a), int(b)       # stored as floats (2.0); a score is whole goals
        g.update(finished=True, score=(a, b) if a is not None and b is not None else None,
                 void=raw.get('status') == 'void',
                 actual=(0 if a > b else 1 if a == b else 2) if a is not None and b is not None else None)
    if g:
        for k in ('finished', 'score', 'void', 'actual'):     # an upcoming game has none of these
            g.setdefault(k, None)
        probs = [p if p is not None else -1 for p in g['prob']]
        g['fav'] = probs.index(max(probs)) if max(probs) >= 0 else None
        g['upcoming'] = sorted((_view(p, lang, names) for p in items
                                if p.get('league') == raw.get('league') and p.get('id') != game_id),
                               key=lambda r: r['kickoff'])[:6]
        date = when(g['kickoff'], '%d %b %Y')
        if lang == 'he':
            seo = (f"{g['home']} נגד {g['away']}: תחזית AI, יחסים והימור ערך ({date})",
                   f"תחזית AI ל{g['home']} נגד {g['away']} ({g['league']}, {date}): הסתברויות ניצחון / תיקו / הפסד "
                   f"של למידת מכונה, יחסי ווינר והימורי ערך, מתעדכן כל 3 שעות.")
        else:
            seo = (f"{g['home']} vs {g['away']} Prediction, Odds & Value Bet ({date})",
                   f"AI prediction for {g['home']} vs {g['away']} ({g['league']}, {date}): machine learning win / draw "
                   f"/ loss probabilities, Winner odds and value bets, updated every 3 hours.")
        if g.get('finished'):           # finished game: the page answers "prediction vs result"
            sc = f"{g['score'][0]}–{g['score'][1]}" if g.get('score') else None
            names3 = [g['home'], tr('draw', 'תיקו'), g['away']]
            fav = g.get('fav')
            pick = (f"{tr('Our AI favoured', 'ה-AI שלנו העדיף')} {names3[fav]} ({g['prob'][fav] * 100:.0f}%)"
                    if fav is not None else '')
            if lang == 'he':
                seo = (f"{g['home']} נגד {g['away']}: תחזית AI ותוצאה ({date})",
                       f"{pick}. " + (f"תוצאת הסיום: {sc}. " if sc else '') + f"תחזית למידת מכונה מול התוצאה האמיתית, {g['league']}.")
            else:
                seo = (f"{g['home']} vs {g['away']}: AI Prediction & Result ({date})",
                       f"{pick}. " + (f"Final score {sc}. " if sc else '') + f"Machine learning prediction vs the real result, {g['league']}.")
        start = g['kickoff'].replace(tzinfo=ISRAEL_TZ).isoformat()
        event = {'@context': 'https://schema.org', '@type': 'SportsEvent', 'name': f"{g['home']} vs {g['away']}",
                 'sport': 'Soccer', 'startDate': start, 'eventStatus': 'https://schema.org/EventScheduled',
                 **({'eventStatus': 'https://schema.org/EventCompleted'} if g.get('finished') else {}),
                 'homeTeam': {'@type': 'SportsTeam', 'name': g['home']},
                 'awayTeam': {'@type': 'SportsTeam', 'name': g['away']},
                 'superEvent': {'@type': 'SportsEvent', 'name': g['league']} if g['league'] else None,
                 'url': SITE_URL + url_for('game', game_id=game_id, **({'lang': 'he'} if lang == 'he' else {}))}
        event = {k: v for k, v in event.items() if v is not None}
    else:
        seo, event = None, None
    html = render_template('game.html', t=TEXT[lang], lang=lang, g=g, game_id=game_id, page='games', seo=seo,
                           jsonld=event)
    return (html, 200) if g else (html, 410)     # no data at all (finished before game_archive existed): gone for good


_ARCH_MEMO = {}


def _archived(game_id):
    """game_archive document, memoised for 30 minutes (crawlers revisit finished games often)."""
    import time as _t
    hit = _ARCH_MEMO.get(game_id)
    if hit and hit[0] > _t.time() - 1800:
        return hit[1]
    from db import get_archived
    try:
        doc = get_archived(game_id)
    except Exception:
        app.logger.exception('archive read failed')
        return None
    if len(_ARCH_MEMO) > 2000:
        _ARCH_MEMO.clear()
    _ARCH_MEMO[game_id] = (_t.time(), doc)
    return doc


_OG_MEMO = {}


@app.route('/og/game/<game_id>.png')
def game_image(game_id):
    """Share-preview picture of a game page (og.py), redrawn when the 3-hourly prediction changes."""
    cache = get_cache()
    item = next((p for p in cache.get('all_predictions', []) if p.get('id') == game_id), None) if cache.ready else None
    if not item:
        return redirect(url_for('static', filename='images/logo-hero.png'), code=302)
    key = (game_id, str(item.get('prediction_timestamp')))
    if key not in _OG_MEMO:
        import og
        g = _view(item, _lang(), cache.get('team_names', {}))
        if len(_OG_MEMO) > 600:
            _OG_MEMO.clear()
        _OG_MEMO[key] = og.game_card(g['home'], g['away'], g['league'], g['kickoff'], g['prob'], g['odds'], g['picked'])
    return Response(_OG_MEMO[key], mimetype='image/png', headers={'Cache-Control': 'public, max-age=3600'})


@app.route('/all')
def games():
    cache = get_cache()
    if not cache.ready:
        return _loading()
    lang, names = _lang(), cache.get('team_names', {})
    league, q, game_id = request.args.get('league', ''), request.args.get('q', '').strip(), request.args.get('game_id', '')
    items = cache.get('all_predictions', [])
    if game_id:                     # old links: the game page has its own URL now
        return redirect(url_for('game', game_id=game_id, **({'lang': 'he'} if lang == 'he' else {})), code=301)

    rows = sorted((_view(g, lang, names) for g in items), key=lambda r: r['kickoff'])
    leagues = sorted({(r['league_key'], r['league']) for r in rows if r['league_key']}, key=lambda x: x[1].lower())
    if league:
        rows = [r for r in rows if r['league_key'] == league]
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in (r['id'] or '').lower() or ql in r['home'].lower() or ql in r['away'].lower()]
    per_page, total = 50, len(rows)
    pages = max(1, -(-total // per_page))
    page_no = max(1, min(request.args.get('page', 1, type=int), pages))
    return render_template('games.html', t=TEXT[lang], lang=lang, rows=rows[(page_no - 1) * per_page: page_no * per_page],
                           total=total, picked=sum(any(r['picked']) for r in rows), leagues=leagues, league=league,
                           q=q, page_no=page_no, pages=pages, page='games')


ISRAEL = ZoneInfo('Asia/Jerusalem')


def _local(ts):
    """Unix seconds -> naive Israel time (the site shows Winner's local times)."""
    return datetime.fromtimestamp(ts, ISRAEL).replace(tzinfo=None) if ts else None


def _teams(title, home_he, away_he, lang):
    if lang == 'he' and home_he:
        return home_he, away_he
    if title and ' vs. ' in title:
        return tuple(title.split(' vs. ', 1))
    return home_he or '', away_he or ''


def _token_name(outcome, side, home, away, lang):
    """What the share pays on, in words: "Larne FC wins", "Not a draw", "Larne FC doesn't win"."""
    he = lang == 'he'
    if outcome == 1:
        return ('תיקו' if he else 'Draw') if side > 0 else ('לא תיקו' if he else 'Not a draw')
    team = home if outcome == 0 else away
    if side > 0:
        return f"{team} מנצחת" if he else f"{team} wins"
    return f"{team} לא מנצחת" if he else f"{team} doesn't win"


@app.route('/sweep')
def sweep():
    """sweep_v1: deep resting buys that catch panic sales, paper-traded by the sweep_catch Lambda every 5 minutes."""
    return _panic_page('sweep')


@app.route('/cs')
def cs():
    """cs_v1: the same Panic catcher on Counter-Strike matches (Lambda sweep_cs, every 5 minutes, paper only)."""
    return _panic_page('cs')


def _cs_token(side, home, away, lang):
    """A Counter-Strike market has one token per team: side +1 = the first team wins, -1 = the second."""
    team = home if side > 0 else away
    return f"{team} מנצחת" if lang == 'he' else f"{team} wins"


def _panic_page(page):
    cache = get_cache()
    if not cache.ready:
        return _loading()
    lang = _lang()
    is_cs = page == 'cs'
    token_name = (lambda o, s, h, a, l: _cs_token(s, h, a, l)) if is_cs else _token_name
    data = cache.get(page, {}) or {}
    st = data.get('status') or {}
    rows = []
    for p in data.get('positions', []):
        home, away = _teams(p.get('poly_title'), p.get('home_team'), p.get('away_team'), lang)
        try:
            kick = datetime.strptime(p.get('match_time') or '', '%Y-%m-%d %H:%M')
        except ValueError:
            kick = _local(p.get('kick_ts'))
        stake, pnl = p.get('stake') or 0.0, p.get('pnl')
        rows.append(dict(id=p['doc_id'], kickoff=kick, home=home, away=away, status=p.get('status'), how=p.get('how'),
                         token=token_name(p.get('outcome'), p.get('side', 1), home, away, lang), level=p.get('level'),
                         c=p.get('c'), L=p.get('L'), T=p.get('T'), q=p.get('q') or 0.0, q_exit=p.get('q_exit') or 0.0,
                         low=p.get('sweep_low'), filled=_local(p.get('fill_ts')), fill_ts=p.get('fill_ts') or 0,
                         mins=p.get('mins_to_kick'), stake=stake, pnl=pnl, liq=p.get('liq_price'),
                         ret=(100 * pnl / stake) if pnl is not None and stake else None,
                         q_sm=p.get('q_sm') or 0.0, stake_sm=p.get('stake_sm') or 0.0, pnl_sm=p.get('pnl_sm'),
                         url=f"https://polymarket.com/event/{p['poly_slug']}" if p.get('poly_slug') else None))
    for r in rows:      # how (and at what price) the shares were sold, for the trades table
        if r['status'] == 'void':                  # the fill was not supported by Polymarket's settled data
            r['state'], r['sold_at'], r['pnl'], r['ret'] = 'void', None, None, None
        elif r['status'] == 'open':
            r['state'], r['sold_at'] = 'selling', None
        elif r['status'] == 'held':
            r['state'], r['sold_at'] = 'held', None
        elif r['how'] == 'target':
            r['state'], r['sold_at'] = 'target', r['T']
        elif r['how'] == 'held to result':
            r['state'], r['sold_at'] = 'result', 1.0 if (r['pnl'] or 0) > 0 else 0.0
        else:   # liquidated, or part at target and the rest before kickoff
            r['state'] = 'kickoff'
            q, qx = r['q'] or 0.0, r['q_exit'] or 0.0
            r['sold_at'] = (qx * (r['T'] or 0) + (q - qx) * (r['liq'] or 0)) / q if q else r['liq']
    closed = sorted((r for r in rows if r['status'] == 'closed'), key=lambda r: r['fill_ts'])
    run = run_sm = 0.0
    for r in closed:
        run += r['pnl'] or 0.0
        run_sm += r['pnl_sm'] or 0.0
        r['running'], r['running_sm'] = run, run_sm
    staked = sum(r['stake'] for r in closed)
    stats = dict(fills=sum(1 for r in rows if r['status'] != 'void'), closed=len(closed), voided=sum(1 for r in rows if r['status'] == 'void'), pnl=run, ret=100 * run / staked if staked else None,
                 staked=staked, target=sum(1 for r in closed if r['how'] == 'target'),
                 open=sum(1 for r in rows if r['status'] == 'open'), held=sum(1 for r in rows if r['status'] == 'held'))
    # the same trades at the size a $1,000 bankroll could rest (sweep.py: SM_BUDGET)
    small = [r for r in closed if r['q_sm'] > 0]
    rows_sm_fills = sum(1 for r in rows if r['q_sm'] > 0 and r['status'] != 'void')
    staked_sm = sum(r['stake_sm'] for r in small)
    stats_sm = dict(pnl=run_sm, closed=len(small), staked=staked_sm, ret=100 * run_sm / staked_sm if staked_sm else None,
                    fills=rows_sm_fills, **(st.get('sm') or {}))
    live = []
    for o in st.get('live') or []:
        home, away = _teams(o.get('title'), o.get('home'), o.get('away'), lang)
        live.append(dict(kickoff=_local(o.get('kick_ts')), home=home, away=away, level=o.get('lvl'), c=o.get('c'),
                         L=o.get('L'), sm=o.get('sm') or 0.0, token=token_name(o.get('o'), o.get('s', 1), home, away, lang)))
    last_run = st.get('last_run')
    last_run = _local(datetime.fromisoformat(last_run).timestamp()) if last_run else None
    points = [dict(x=r['filled'].strftime('%Y-%m-%dT%H:%M'), y=round(r['running'], 2)) for r in closed if r['filled']]
    points_sm = [dict(x=r['filled'].strftime('%Y-%m-%dT%H:%M'), y=round(r['running_sm'], 2)) for r in small if r['filled']]
    return render_template('sweep.html', t=TEXT[lang], lang=lang, stats=stats, small=stats_sm, points_sm=points_sm, status=st, last_run=last_run, live=live,
                           open=sorted((r for r in rows if r['status'] in ('open', 'held')), key=lambda r: -r['fill_ts']),
                           closed=closed[::-1], trades=sorted(rows, key=lambda r: -r['fill_ts']), points=points,
                           page=page, cs=is_cs)


_LIVE_MEMO = {}


def _group_errors(errors):
    """The bot logs one error per order ("buy <order key>: rejected <message>"). Identical problems are merged into one
    line with a count, and Polymarket's 403 (maintenance or a block) gets a plain explanation."""
    groups = {}
    for e in errors:
        m = re.match(r'(buy|sell|liquidate|cancel) \S+: (.*)', e)
        kind, msg = (m.group(1), m.group(2)) if m else ('', e)
        if '403' in msg and ('Cloudflare' in msg or 'maintenance' in msg):
            key = ('403', kind)
        else:
            key = (msg, kind)
        groups[key] = groups.get(key, 0) + 1
    out = []
    for (msg, kind), n in groups.items():
        if msg == '403':
            out.append(tr(f"{n} {'order' if n == 1 else 'orders'} refused by Polymarket (403). This is usually maintenance "
                          "on Polymarket's side; the bot tries again every minute.",
                          f"{n} פקודות נדחו על ידי פולימרקט (403). בדרך כלל זו תחזוקה אצל פולימרקט; הבוט מנסה שוב כל דקה."))
        elif kind and n > 1:
            out.append(f"{n} × {kind}: {msg}")
        elif kind:
            out.append(f"{kind}: {msg}")
        else:
            out.append(msg if n == 1 else f"{n} × {msg}")
    return out
LIVE_START = 1796836680    # 2026-12-09 17:18 UTC: sweep_live switched to mode "live" (start of the money chart)


@app.route('/live')
def live():
    """sweep_live: the Panic catcher with real money (Lambda sweep_live, every minute). Read fresh (30 s memo), not from
    the 3-hour cache, because it shows a real account."""
    import time as _t
    from db import get_live
    lang = _lang()
    if _LIVE_MEMO.get('at', 0) < _t.time() - 30:
        try:
            _LIVE_MEMO.update(data=get_live(), at=_t.time())
        except Exception:
            app.logger.exception('live read failed')
    data = _LIVE_MEMO.get('data') or dict(positions=[], status={}, control={}, games=[])
    st, ctl = data.get('status') or {}, data.get('control') or {}
    now_ts = int(_t.time())
    rows = []
    for p in data.get('positions', []):
        home, away = _teams(p.get('title'), p.get('home'), p.get('away'), lang)
        bq, sq = p.get('shares_bought') or 0.0, p.get('shares_sold') or 0.0
        proceeds = p.get('proceeds') or 0.0
        rows.append(dict(id=p['doc_id'], home=home, away=away, token=_token_name(p.get('o'), p.get('s', 1), home, away, lang),
                         status=p.get('status'), how=p.get('how'), note=p.get('note'), bought=_local(p.get('first_fill_ts')),
                         fill_ts=p.get('first_fill_ts') or 0, kickoff=_local(p.get('kick_ts')), q=bq, sold=sq,
                         held=p.get('held_shares') or 0.0, avg=p.get('avg_buy'), cost=p.get('cost') or 0.0,
                         sold_avg=(proceeds / sq) if sq else None, T=p.get('T'), pnl=p.get('pnl'),
                         closed_ts=int(datetime.fromisoformat(p['closed_at']).timestamp()) if p.get('closed_at') else None,
                         ret=(100 * p['pnl'] / p['cost']) if p.get('pnl') is not None and p.get('cost') else None))
    rows.sort(key=lambda r: -r['fill_ts'])
    closed = sorted((r for r in rows if r['status'] in ('closed', 'settled')), key=lambda r: r['closed_ts'] or r['fill_ts'])
    # money progress: cumulative profit of finished trades, from the go-live moment to now (Israel time, ms for the chart)
    run, points = 0.0, [dict(x=LIVE_START * 1000, y=0.0, label=tr('Went live', 'עלה לאוויר'))]
    for r in closed:
        run += r['pnl'] or 0.0
        points.append(dict(x=(r['closed_ts'] or r['fill_ts']) * 1000, y=round(run, 2), d=round(r['pnl'] or 0.0, 2),
                           label=f"{r['home']} {tr('vs', 'נגד')} {r['away']}: {r['token']}"))
    points.append(dict(x=now_ts * 1000, y=round(run, 2), label=tr('Now', 'עכשיו')))
    spent = sum(r['cost'] for r in closed)
    stats = dict(pnl=run, closed=len(closed), spent=spent, ret=100 * run / spent if spent else None,
                 wins=sum(1 for r in closed if (r['pnl'] or 0) > 0),
                 open=sum(1 for r in rows if r['status'] in ('open', 'held')))
    # open orders, one group per game: buys renew themselves until 14 min before kickoff; sells rest until 5 min before
    games = {}
    for b in st.get('book') or []:
        home, away = _teams(b.get('title'), b.get('home'), b.get('away'), lang)
        left = max((b.get('size') or 0) - (b.get('matched') or 0), 0)
        o = dict(b, token=_token_name(b.get('o'), b.get('s', 1), home, away, lang), left=left,
                 usd=(b.get('price') or 0) * left, buy=b.get('side') == 'BUY')
        g = games.setdefault((b.get('kick_ts'), home, away), dict(home=home, away=away, kick_ts=b.get('kick_ts'), orders=[]))
        g['orders'].append(o)
    book = sorted(games.values(), key=lambda g: g['kick_ts'] or 0)
    for g in book:
        g['orders'].sort(key=lambda o: (not o['buy'], o.get('expires_ts') or 0))
        g['stop_ts'] = (g['kick_ts'] or 0) - 14 * 60
        g['usd'] = sum(o['usd'] for o in g['orders'] if o['buy'])
    n_orders = sum(len(g['orders']) for g in book)
    # when the book is empty: the next games the bot will quote (it starts 3 h before kickoff)
    upcoming = []
    for gm in sorted(data.get('games') or [], key=lambda g: g.get('kick_ts') or 0):
        k = gm.get('kick_ts') or 0
        if k - 14 * 60 > now_ts:
            home, away = _teams(gm.get('poly_title'), gm.get('home'), gm.get('away'), lang)
            upcoming.append(dict(home=home, away=away, kick_ts=k, start_ts=max(k - 3 * 3600, now_ts)))
    last_run = st.get('last_run')
    last_ts = int(datetime.fromisoformat(last_run).timestamp()) if last_run else None
    last_run = _local(last_ts)
    stale = last_ts is None or now_ts - last_ts > 300
    res = st.get('result') or {}
    plan = []
    for o in res.get('plan') or []:
        home, away = _teams(o.get('title'), o.get('home'), o.get('away'), lang)
        plan.append(dict(o, kickoff=_local(o.get('kick_ts')), home=home, away=away,
                         token=_token_name(o.get('o'), o.get('s', 1), home, away, lang)))
    return render_template('live.html', t=TEXT[lang], lang=lang, page='live', rows=rows, stats=stats, points=points,
                           status=st, control=ctl, mode=ctl.get('mode') or 'off', book=book, n_orders=n_orders,
                           upcoming=upcoming[:4], last_run=last_run, last_ts=last_ts, stale=stale, now_ts=now_ts,
                           live_start=_local(LIVE_START),
                           errors=_group_errors(res.get('errors') or []), plan=plan, skipped=res.get('skipped') or {})


@app.route('/news')
@app.route('/insider')
def retired_tabs():
    """The News catcher (to 2026-12-06) and the Insider follower (to 2026-12-08) were retired."""
    return redirect(url_for('dashboard'), code=301)


@app.route('/about')
def about():
    lang = _lang()
    return render_template('about.html', t=TEXT[lang], lang=lang, models=MODELS, page='about')


@app.route('/health')
def health():
    """Also the keep-warm target (Cloud Scheduler, every 10 min): refreshes stale data so visitors don't wait."""
    get_cache()
    return {'status': 'ok'}


@app.route('/cache-status')
def cache_status():
    return get_cache().info()


@app.route('/robots.txt')
def robots():
    """Every crawler may read everything; points them to the sitemap."""
    return Response(f"User-agent: *\nAllow: /\n\nSitemap: {SITE_URL}/sitemap.xml\n", mimetype='text/plain')


@app.route('/sitemap.xml')
def sitemap():
    """Every public page in English and Hebrew (hreflang pairs), including a page per open game."""
    cache = get_cache()
    if not cache.ready:
        return Response('loading', 503, {'Retry-After': '30'})
    now = datetime.now(ISRAEL_TZ).strftime('%Y-%m-%d')
    pages = [(url_for(e), now, 'hourly' if e != 'about' else 'monthly') for e in ('dashboard', 'games', 'sweep', 'cs', 'live', 'about')]
    for p in cache.get('all_predictions', []):
        if p.get('id'):
            ts = p.get('prediction_timestamp')
            pages.append((url_for('game', game_id=p['id']), ts.strftime('%Y-%m-%d') if ts else now, 'hourly'))
    try:                                # finished games keep their page (prediction vs result): last 60 days
        from db import list_archived
        since = (datetime.now(ISRAEL_TZ) - timedelta(days=60)).strftime('%Y-%m-%d %H:%M')
        for gid, mt in list_archived(since):
            pages.append((url_for('game', game_id=gid), (mt or now)[:10], 'weekly'))
    except Exception:
        app.logger.exception('sitemap: archive list failed')
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">']
    for path, mod, freq in pages:
        en, he = SITE_URL + path, SITE_URL + path + '?lang=he'
        alts = (f'<xhtml:link rel="alternate" hreflang="en" href="{en}"/>'
                f'<xhtml:link rel="alternate" hreflang="he" href="{he}"/>'
                f'<xhtml:link rel="alternate" hreflang="x-default" href="{en}"/>')
        for loc in (en, he):
            out.append(f'<url><loc>{loc}</loc><lastmod>{mod}</lastmod><changefreq>{freq}</changefreq>{alts}</url>')
    out.append('</urlset>')
    return Response('\n'.join(out), mimetype='application/xml')


@app.template_filter('pct')
def pct(x, digits=1, signed=True):
    if x is None:
        return '–'
    return f"{x:+.{digits}f}%" if signed else f"{x:.{digits}f}%"


@app.template_filter('usd')
def usd(x, digits=2):
    """Dollar amount with thousands separators: 1000 -> 1,000.00."""
    return '–' if x is None else f"{x:,.{digits}f}"


@app.template_filter('num')
def num(x, digits=2, signed=False):
    if x is None:
        return '–'
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


_HE_DAYS = dict(Mon="יום ב׳", Tue="יום ג׳", Wed="יום ד׳", Thu="יום ה׳", Fri="יום ו׳", Sat="שבת", Sun="יום א׳")
_HE_MONTHS = dict(Jan="ינו׳", Feb="פבר׳", Mar="מרץ", Apr="אפר׳", May="מאי", Jun="יוני", Jul="יולי", Aug="אוג׳",
                  Sep="ספט׳", Oct="אוק׳", Nov="נוב׳", Dec="דצמ׳")


@app.template_filter('when')
def when(d, fmt='%d %b %H:%M'):
    if not d:
        return '–'
    if _lang() != 'he':
        return d.strftime(fmt)
    fmt = fmt.replace('%a', '\x01').replace('%b', '\x02')       # Hebrew day and month names
    return d.strftime(fmt).replace('\x01', _HE_DAYS[d.strftime('%a')]).replace('\x02', _HE_MONTHS[d.strftime('%b')])


@app.template_filter('ts_when')
def ts_when(ts, fmt='%d %b %H:%M'):
    return when(_local(ts), fmt)


# stylesheet version (its content hash): a new deploy gets a new URL, so no browser keeps an old copy
CSS_V = hashlib.md5(open(os.path.join(app.static_folder, 'css', 'app.css'), 'rb').read()).hexdigest()[:10]


@app.context_processor
def helpers():
    def url(**changes):
        """Current page URL with some query parameters changed (None removes one)."""
        args = request.args.to_dict()
        args.pop('model_type', None)
        args.pop('ev_threshold', None)
        args.update(changes)
        qs = urlencode({k: v for k, v in args.items() if v is not None and v != ''})
        return request.path + (f"?{qs}" if qs else '')
    def seo_links():
        """Canonical and language URLs of this page: only the path and the language count (filters, sorting and
        paging are views of the same page)."""
        en = SITE_URL + request.path
        he = en + '?lang=he'
        return dict(canonical=he if _lang() == 'he' else en, en=en, he=he)
    hl = 'he' if _lang() == 'he' else None      # link parameter: English pages carry no lang= at all
    return dict(url=url, hl=hl, year=datetime.now().year, SEO=SEO, SITE_URL=SITE_URL, seo_links=seo_links, CSS_V=CSS_V, tr=tr, he=_lang() == 'he')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8081)), debug=os.environ.get('FLASK_DEBUG') == '1')
