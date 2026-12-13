# sweep_live — the Panic catcher with real money (built 2026-12-09)

**What it does:** trades the owner's real Polymarket account with the sweep_v1 rule (`SWEEP_V1.md`).
- It copies the simulated Panic catcher's current buy orders (`meta/sweep_state`, refreshed every 5 min) and sizes them for a small real budget.
- It keeps them on the real order book, records real fills, sells at the target, and sells what is left before kickoff.
- **Code:** `live.py`, handler `live.lambda_handler`. **Lambda:** `sweep_live`, every minute, reserved concurrency 1, 55 s timeout.
- **Site tab:** `/live` "Real money" (noindex, not in the sitemap).

## The switch: Firestore `meta/live_control`
| field | meaning |
|---|---|
| `mode` | `live`: full trading. `observe`: logs in, reads the account, shows the orders it *would* place (`meta/live_status.result.plan`), sends nothing. `off` / `exit_only`: cancel our buys, no new buys, keep selling what we hold. `halt`: emergency stop, cancels every order of ours (sells too) and sends nothing. |
| `budget_usd` | Most money in our buy orders plus held shares (cost). Started at 50; 1000 since 2026-12-13. |
| `shares_per_order` | Shares per order (whole orders are handed out until the budget is used). Started at 15; 50 since 2026-12-13. |
| `daily_loss_limit_usd` | If positions closed today (Israel time) lost this much, the bot sets `mode=exit_only` itself and writes `reason`. |

## Only our own orders
The account also holds the owner's own bets and open orders.
- The bot registers every order it places in `live_orders/{order_id}` the moment Polymarket accepts it.
- It only ever cancels, sells or counts registered orders and their trades. Unknown orders are never touched, in any mode.
- If registering fails, the new order is cancelled at once.
- If a placement times out, the bot keeps an "intent". When an order with that token, side, price, size and time turns up later, it is adopted, so its fills are not lost.

## Rules
- **Buys:**
  - post-only GTD limit BUYs at the paper price L, with the Yes token for side +1 and the No token for side −1 (gamma `clobTokenIds`, outcomes must be ["Yes","No"]);
  - whole shares, at least `orderMinSize` (5);
  - each order expires after at most 15 min, or at kickoff − 10 min (Polymarket ends GTD orders 1 min before the stated time);
  - kickoff = the earlier of Winner's and Polymarket's `gameStartTime`; if the two differ by more than 15 min there are no buys;
  - one order per (game, outcome, side, level); re-placed when the price or size changes or it has less than 5 min left;
  - no buys within 14 min of kickoff;
  - after a fill, that order is not re-quoted for 60 min.
- **Fresh price check:** the paper price can be up to ~13 min old, so the bot re-reads the live mid and re-applies the paper level rule. A bid that is now too close to the price is skipped.
- **Budget:** whole orders of `shares_per_order`, handed out in the paper $1,000 book's priority ("No" side, nearest kickoff, level A first) until `budget_usd` minus held-share cost is used up. Polymarket itself rejects anything the free cash can't pay for, and the bot stops placing for that run.
- **Exits:**
  - one GTC SELL at the target T for all shares held (not post-only: if the price is already above T it sells at once);
  - from kickoff − 5 min: cancel it and FAK-sell everything, any size, never below mid − 5¢, and never without a mid;
  - unsold at kickoff → `held`, settled two hours after kickoff once Polymarket has resolved it. **Winnings must be claimed on polymarket.com.**
- **Fills:**
  - from `list_account_trades`, matched by our order ids;
  - maker fills at our own price; taker fills priced from the makers we hit;
  - one position per token while open;
  - FAILED trades are dropped: a position with no valid buy becomes `void`, and a closed position re-opens if a sale failed.
- **Safety:**
  - no buys when Polymarket's location check says blocked or fails, the paper data is more than 8 min old, gamma or the price feed is down (exits still run), or the key does not own the wallet;
  - a refused cancel blocks new orders for that game in that run;
  - every error passes through `clean()` (no long hex strings), and only one run at a time (lease plus reserved concurrency 1);
  - the run stops placing 15 s before the Lambda time-out.

## Account and secret
- **SDK:** `polymarket-client==0.22.0` (Polymarket's unified SDK, import name `polymarket`). Our own matcher was renamed `polymarket.py` → `poly_match.py` to avoid the name clash.
- **Collateral:** pUSD. Deposits through polymarket.com are converted automatically.
- **Secret:** AWS Secrets Manager `polymarket/live-trading` (il-central-1) = `{"private_key": "...", "wallet": "0x..."}`.
  - `wallet` is the Polymarket account's address (profile menu); `private_key` is that account's exported key.
  - The Lambda role `winner-lambda-role` has the inline policy `read-polymarket-live-secret`.
  - The key is never printed or stored anywhere else.

## Firestore
- `live_positions/{key}_{first fill ts}`: token, cond, T, kick_ts, `buys` / `sells` (one entry per trade and order: price, size, ts, status, fee), shares_bought, cost, shares_sold, proceeds, held_shares, status (open / held / closed / settled / void), how, pnl.
- `live_orders/{order_id}`: every order we placed (kind entry / exit / liquidate, key, token, price, size, expiry).
- `meta/live_state`: cooldowns, market cache, intents, `had_orders`.
- `meta/live_status`: last run for the site (mode, cash, our book, plan, errors, today_pnl).

## Testing
- `python3 test_live.py` runs an offline simulation (fake account plus fake Firestore, 48 checks). An independent review on 2026-12-09 found 3 critical and 4 high issues in the first version; all were fixed and are covered by tests. The checks cover:
  - placing, re-placing and avoiding churn;
  - fills, the cooldown, the target exit, partial exits and liquidation with the fee;
  - held-to-result settlement and on-chain failure;
  - off, stale paper data, unknown orders, a failed cancel, the budget and the loss limit;
  - the owner's own orders left untouched, duplicates, no mid at kick−5, off/halt with a position, a kickoff mismatch, a stale paper price, gamma down, small fills;
  - a failed sale re-opening, taker proceeds, a failed registration and a timed-out placement adopted.
- **Rollout:**
  1. `observe` (check the login, cash, approvals and planned orders);
  2. `live` with $50 (2026-12-09 to 12-13: no fills, the paper bot had none either), comparing every real fill with the paper one;
  3. raise `budget_usd`: $1,000, 50 shares per order, daily loss limit $100 since 2026-12-13 (owner's choice).

## Second review (2026-12-09)
No regressions. Fixes made after it:
- **Order filled before it could be registered:** if registration fails and the cancel is refused (it already filled), the order is kept in `live_state.pending_reg` and registered on the next run, so its fills are recorded.
- **Never sell twice:** before any sale, our earlier sell orders are re-read (`get_order`). Shares they sold that the trade list doesn't show yet are subtracted, and a sale still being processed (delayed, live FAK, or a timed-out sell intent) blocks a new one. A repeated sale would otherwise come out of the owner's own shares.
- **Crash before saving state:** `had_orders` is written at placement time, so a crash followed by `off` still logs in and records fills.
- **Rate limits:** 429s are "not accepted" (no intent). Intent adoption needs an exact match within −10 s … +90 s.
- **Other:** a trade of ours against one of the owner's own orders is reported as an error; when cash runs out, the lowest-priority buys are the ones skipped; the market cache is pruned after a day.
- **Recommended:** a separate Polymarket account just for the bot removes every remaining interaction with the owner's own orders, bets and cash.

## First real-account check (2026-12-09, observe)
- Login OK, wallet type POLY_PROXY, location IL not blocked.
- `cash_usd` 279: the balance includes money the owner's own open orders reserve. The budget ($50) caps the bot.
- Approvals: only the perps deposit contract is missing (not used); all exchange approvals are in place.
- Plan: 11 orders, $50.

## Things to confirm during the first live week
- Does `get_balance_allowance` cash already exclude what open orders reserve? The bot adds its own resting buys back, and Polymarket rejects anything unaffordable, so either way is safe.
- Do our fills show up in `list_account_trades` within a minute, and do fees match `fee(p) = 0.05·p·(1−p)` per share?
- Are winning shares held to the result redeemed automatically, or do they need a manual claim?
