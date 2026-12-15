"""cs_v1: the Panic catcher (sweep.py) on Counter-Strike match-winner markets. PAPER ONLY: no order is ever sent.

Why: research/ideas/sweep_wide replayed sweep_v1's rules (without the Winner check) on ~47k non-Winner Polymarket sports
markets, Jul - Nov 2026. Counter-Strike was the only group positive in both periods with many fills:
+24% / +48% per $ spent, ~50-80 fills a month, ~$235-415 a month at 500 shares per order. Fills are small (median 19
shares through our price). CS matches run around the clock, so this fills the hours when Winner has no football.

Every 5 minutes (Lambda sweep_cs, same image, handler sweep_cs.lambda_handler):
  1. Universe: Gamma moneyline markets of the "counter-strike" series that are open and accept orders, with
     gameStartTime as kickoff. Market outcome 0 = the first team ("Yes" token in sweep.py terms), outcome 1 = the second.
  2. sweep.run() with this universe and book CS: the same bids, fills, exits, liquidation, settlement and fill check as
     the football book, minus the Winner check (no fair price exists for these markets).
Firestore: cs_positions/{id} (one per fill), meta/cs_state (last run's orders, cooldowns), meta/cs_status (for the site).
"""
import os, json, logging, traceback
import pandas as pd

import sweep

log = logging.getLogger("sweep_cs"); log.setLevel(logging.INFO)

MODEL = "cs_v1"
SERIES = "counter-strike"
BOOK = dict(model=MODEL, pos_col="cs_positions", state_doc="cs_state", status_doc="cs_status", need_wf=False)
AHEAD_H = 12          # markets starting in the next 12 h (quoting itself is limited to kick-3h .. kick-10min)
ISRAEL = "Asia/Jerusalem"


def universe(now):
    """Open Counter-Strike match-winner markets starting within AHEAD_H, in sweep_universe's shape.
    Gamma has no reliable series filter for open games, so moneyline markets are listed by endDate (a game market ends
    a few hours after its start) and filtered by the event's seriesSlug."""
    games, off = [], 0
    while off <= 2000:
        page = sweep._get(sweep.GAMMA_MARKETS, dict(
            closed="false", sports_market_types="moneyline", limit=100, offset=off, order="endDate", ascending="true",
            end_date_min=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            end_date_max=(now + pd.Timedelta(hours=AHEAD_H + 24)).strftime("%Y-%m-%dT%H:%M:%SZ"))) or []
        for m in page:
            e = (m.get("events") or [{}])[0]
            if e.get("seriesSlug") != SERIES or not m.get("acceptingOrders") or m.get("closed"):
                continue
            try:
                tok = json.loads(m.get("clobTokenIds") or "[]"); oc = json.loads(m.get("outcomes") or "[]")
                kick = pd.Timestamp(m.get("gameStartTime") or e.get("startTime"))
            except (ValueError, TypeError):
                continue
            if len(tok) != 2 or len(oc) != 2 or pd.isna(kick):
                continue
            kick = kick.tz_localize("UTC") if kick.tzinfo is None else kick.tz_convert("UTC")
            if not now < kick <= now + pd.Timedelta(hours=AHEAD_H):
                continue
            fs = m.get("feeSchedule") or {}
            title = e.get("title") or m.get("question") or ""
            games.append(dict(
                uid=f'cs_{m["conditionId"][2:18]}', kick_ts=int(kick.timestamp()),
                match_time=kick.tz_convert(ISRAEL).strftime("%Y-%m-%d %H:%M"),
                home=oc[0], away=oc[1], en_home=oc[0], en_away=oc[1], poly_title=f"{oc[0]} vs. {oc[1]}",
                poly_slug=e.get("slug"), league=title.split(" - ", 1)[1] if " - " in title else SERIES,
                en_league=title.split(" - ", 1)[1] if " - " in title else SERIES, volume=float(m.get("volumeNum") or 0),
                outcomes=[dict(o=0, cond=m["conditionId"], token=tok[0], wf=None,
                               fee_rate=float(fs.get("rate", 0.05)) if m.get("feesEnabled", True) else 0.0)]))
        if len(page) < 100:
            break
        off += 100
    return dict(games=games, updated=now.isoformat())


def run(now=None, dry=False):
    now = pd.Timestamp.now("UTC") if now is None else pd.Timestamp(now)
    uni = universe(now)
    out = sweep.run(now=now, dry=dry, book=BOOK, uni=uni)
    out["universe"] = len(uni["games"])
    return out


def lambda_handler(event, context):
    dry = bool((event or {}).get("dry_run")) or os.environ.get("DRY_RUN") == "1"
    try:
        out = run(dry=dry)
    except Exception as e:
        log.error("sweep_cs failed: %s\n%s", e, traceback.format_exc())
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}
    log.info("result %s", out)
    return {"statusCode": 200, "body": json.dumps(out, default=str)}
