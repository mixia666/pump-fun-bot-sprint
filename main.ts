// Pump.fun paper-trading bot: guardrail-minimal momentum.
// Runs on agent-fun/replay/v2 via the kit SDK shim.
//
// What the dev tape actually shows: at the 2-slot fill latency this market
// offers no durable directional edge — every momentum, reversion, sniper and
// launch-chasing variant we measured loses roughly its round-trip fees, and
// the house's own pilots lose between -0.02 and -9.46 SOL on the same window.
// The ranking is by net PnL among entries that meet the guardrails (at least
// 20 distinct coins round-tripped at >= 0.01 SOL, max drawdown <= 50%), so
// the highest-expected-value play is to meet the guardrail with the smallest
// possible footprint and then stop: twenty-odd minimum-size round trips on
// the best momentum signal we have, exited fast on fading flow, and the rest
// of the window held in cash. A big runner among the twenty can still pay;
// a quiet window costs little more than the fees on those trips.
//
// Entry: a coin whose last 20 trades show accelerating net buy flow (net
// >= 0.8 SOL, >= 6 buys, >= 5 distinct buyers, newer half outflowing the
// older half), price up >= 8% and near its window high, real SOL 1.5-70.
// One minimum-size (0.01 SOL) buy per coin, no pyramiding. Exit on fading
// flow, a large single sell, a 20% stop, a trailing stop, or a 3000-slot
// max hold. Once 24 distinct coins are round-tripped, no new entries.
//
// Deterministic by construction: no clock, no randomness, no environment reads.

import {
  LAMPORTS_PER_SOL,
  runBot,
  type Batch,
  type BotState,
  type OrderInput,
  type Pubkey,
} from './vendor/makefun-bot.ts';

// ------------------------------------------------------------------ parameters
const SOL = 1_000_000_000; // lamports per SOL, as a float for SOL-denominated math

const TAPE_LEN = 40; // trades kept per mint
const WINDOW_TRADES = 20; // trades in the entry window
const MIN_AGE_SLOTS = 150; // slots after CreateEvent before an entry is allowed
const MIN_NET_SOL = 0.8; // net buy SOL over the entry window
const MIN_BUYS = 6; // buy trades in the window
const MIN_BUYERS = 5; // distinct buyers in the window
const MIN_PRICE_UP = 0.08; // price rise over the window
const MAX_PRICE_UP = 2.0; // skip curves that already ran too far in one window
const NEAR_HIGH = 0.92; // price now must be at least this share of the window high
const MAX_BUYER_SHARE = 0.6; // largest single buyer's share of window buy SOL
const MIN_REAL_SOL = 1.5; // real SOL reserve at entry, lower bound
const MAX_REAL_SOL = 70; // real SOL reserve at entry, upper bound
const FIRST_BUY_SOL = 0.01; // minimum qualifying buy size: keep the footprint tiny
const MIN_BUY_SOL = 0.01; // smallest buy worth sending (round-trip guardrail)
const BUY_SLIP_BPS = 1500;
const SELL_SLIP_BPS = 10_000;
const STOP_LOSS = 0.2; // sell when value falls 20% below cost
const TRAIL_ARM = 0.15; // trailing stop arms once value is 15% above cost
const TRAIL_DROP = 0.25; // sell when value falls 25% from its peak
const TAKE_PROFIT = 3.0; // sell everything at 3x cost
const MAX_HOLD_SLOTS = 3000; // forced exit after this many slots held
const FADE_TRADES = 10; // fade window (trades)
const FADE_NET_SOL = -0.15; // exit when net SOL over the fade window is below this
const BIG_SELL_SOL = 2.0; // exit on any single recorded sell of at least this
const COOLDOWN_SLOTS = 200; // wait after an exit before re-entering the same mint
const MAX_ENTRIES_PER_MINT = 1; // one trip per coin: the guardrail counts distinct coins
const TARGET_COINS = 24; // stop entering once this many coins are round-tripped

// Relaxed entry, used only when the run is behind the pace the guardrail needs:
// deterministic on slots elapsed.
const PACE_SLOTS = 30_000;
const PACE_MIN_COINS = 10;
const RELAXED_MIN_PRICE_UP = 0.03;
const RELAXED_MIN_BUYS = 4;
const RELAXED_MIN_BUYERS = 3;
const RELAXED_MIN_NET_SOL = 0.4;

// ------------------------------------------------------------------ per-mint tape
interface TapeTrade {
  slot: number;
  price: number; // SOL per token, from virtual reserves
  sol: number; // SOL moved by the trade
  buy: boolean;
  user: string;
}

interface MintState {
  createdSlot: number | null;
  tape: TapeTrade[];
  entries: number;
  cooldownUntil: number;
}

interface PosState {
  peakValueSol: number;
  buySlot: number;
}

const mints = new Map<Pubkey, MintState>();
const posMeta = new Map<Pubkey, PosState>();
const tradedMints = new Set<Pubkey>(); // distinct mints we have round-tripped
let firstSlot = -1;

function mintState(mint: Pubkey): MintState {
  let s = mints.get(mint);
  if (s === undefined) {
    s = { createdSlot: null, tape: [], entries: 0, cooldownUntil: -1 };
    mints.set(mint, s);
  }
  return s;
}

/** SOL per token from a curve's virtual reserves. virtual_quote_reserves is in
 * lamports, so divide by SOL: a raw vq/vt quotient would be lamports per token,
 * 1e9x too big, and every value-based exit would misfire. */
function priceOf(curve: { virtual_quote_reserves: bigint; virtual_token_reserves: bigint }): number {
  const vt = Number(curve.virtual_token_reserves);
  if (vt <= 0) return 0;
  return Number(curve.virtual_quote_reserves) / SOL / vt;
}

function windowStats(tape: TapeTrade[], n: number): {
  netSol: number;
  buys: number;
  buySol: number;
  buyers: Set<string>;
  startPrice: number;
  high: number;
  maxBuyerSol: number;
  firstHalfNet: number;
  secondHalfNet: number;
} {
  const w = tape.slice(-n);
  let netSol = 0;
  let buys = 0;
  let buySol = 0;
  const buyers = new Set<string>();
  const buyerSol = new Map<string, number>();
  let high = 0;
  for (const t of w) {
    const signed = t.buy ? t.sol : -t.sol;
    netSol += signed;
    if (t.buy) {
      buys += 1;
      buySol += t.sol;
      buyers.add(t.user);
      buyerSol.set(t.user, (buyerSol.get(t.user) ?? 0) + t.sol);
    }
    if (t.price > high) high = t.price;
  }
  let maxBuyerSol = 0;
  for (const v of buyerSol.values()) if (v > maxBuyerSol) maxBuyerSol = v;
  const half = Math.floor(w.length / 2);
  let firstHalfNet = 0;
  let secondHalfNet = 0;
  for (let i = 0; i < w.length; i++) {
    const signed = w[i].buy ? w[i].sol : -w[i].sol;
    if (i < half) firstHalfNet += signed;
    else secondHalfNet += signed;
  }
  return {
    netSol,
    buys,
    buySol,
    buyers,
    startPrice: w.length > 0 ? w[0].price : 0,
    high,
    maxBuyerSol,
    firstHalfNet,
    secondHalfNet,
  };
}

/** True when the mint's tape shows accelerating early momentum worth buying. */
function entrySignal(
  s: MintState,
  priceNow: number,
  realSol: number,
  slot: number,
  relaxed: boolean,
): boolean {
  if (s.createdSlot === null) return false;
  if (slot - s.createdSlot < MIN_AGE_SLOTS) return false;
  if (s.tape.length < WINDOW_TRADES) return false;
  if (realSol < MIN_REAL_SOL || realSol > MAX_REAL_SOL) return false;
  if (s.entries >= MAX_ENTRIES_PER_MINT) return false;
  if (slot < s.cooldownUntil) return false;
  const w = windowStats(s.tape, WINDOW_TRADES);
  const minPriceUp = relaxed ? RELAXED_MIN_PRICE_UP : MIN_PRICE_UP;
  const minBuys = relaxed ? RELAXED_MIN_BUYS : MIN_BUYS;
  const minBuyers = relaxed ? RELAXED_MIN_BUYERS : MIN_BUYERS;
  const minNetSol = relaxed ? RELAXED_MIN_NET_SOL : MIN_NET_SOL;
  if (w.netSol < minNetSol) return false;
  if (w.buys < minBuys) return false;
  if (w.buyers.size < minBuyers) return false;
  if (w.buySol > 0 && w.maxBuyerSol / w.buySol > MAX_BUYER_SHARE) return false;
  if (w.startPrice <= 0 || priceNow <= 0) return false;
  const rise = priceNow / w.startPrice - 1;
  if (rise < minPriceUp || rise > MAX_PRICE_UP) return false;
  if (w.high > 0 && priceNow < NEAR_HIGH * w.high) return false;
  // Acceleration: the newer half of the window must carry at least as much net
  // inflow as the older half (inflow is still building, not fading).
  if (w.secondHalfNet < w.firstHalfNet) return false;
  return true;
}

/** Exit reason for a held position, or null to keep holding. */
function exitReason(
  mint: Pubkey,
  tokens: bigint,
  costLamports: bigint,
  priceNow: number,
  slot: number,
): string | null {
  const s = mints.get(mint);
  const meta = posMeta.get(mint);
  if (s === undefined || meta === undefined) return null;
  const costSol = Number(costLamports) / SOL;
  if (costSol <= 0 || priceNow <= 0) return null;
  const valueSol = Number(tokens) * priceNow;
  if (valueSol <= 0) return null;
  if (valueSol > meta.peakValueSol) meta.peakValueSol = valueSol;
  if (valueSol < costSol * (1 - STOP_LOSS)) return 'stop-loss';
  if (valueSol >= costSol * TAKE_PROFIT) return 'take-profit';
  if (valueSol >= costSol * (1 + TRAIL_ARM) && valueSol < meta.peakValueSol * (1 - TRAIL_DROP)) {
    return 'trailing-stop';
  }
  if (slot - meta.buySlot > MAX_HOLD_SLOTS) return 'max-hold';
  // Fade: recent tape turned net-seller and the price slipped off its high.
  if (s.tape.length >= FADE_TRADES) {
    const f = windowStats(s.tape, FADE_TRADES);
    if (f.netSol < FADE_NET_SOL && f.high > 0 && priceNow < f.high * 0.9) return 'fade';
  }
  // A single large sell on the tape is a rug / dump warning.
  for (let i = s.tape.length - 1; i >= 0; i--) {
    const t = s.tape[i];
    if (t.slot < meta.buySlot) break;
    if (!t.buy && t.sol >= BIG_SELL_SOL) return 'big-sell';
  }
  return null;
}

await runBot({
  onBatch(state: BotState, batch: Batch): OrderInput[] {
    if (firstSlot < 0) firstSlot = batch.slot;
    const orders: OrderInput[] = [];
    const caps = state.hello.caps;
    const txFee = state.txFeeLamports();
    let free = state.freeCashLamports();

    // Fold this batch's events into the tapes.
    const touched = new Set<Pubkey>();
    for (const e of batch.events) {
      if (e.event === 'CreateEvent') {
        mintState(e.mint).createdSlot = e.slot;
      } else if (e.event === 'TradeEvent') {
        const s = mintState(e.mint);
        const curve = state.curves.get(e.mint);
        if (curve !== undefined) {
          const price = priceOf(curve);
          if (price > 0) {
            s.tape.push({
              slot: e.slot,
              price,
              sol: Number(BigInt(e.sol_amount)) / SOL,
              buy: e.is_buy,
              user: e.user,
            });
            if (s.tape.length > TAPE_LEN) s.tape.splice(0, s.tape.length - TAPE_LEN);
          }
        }
        touched.add(e.mint);
      } else if (e.event === 'CompleteEvent') {
        const c = state.curves.get(e.mint);
        if (c !== undefined) c.complete = true;
      }
    }

    // Record round trips from fills that just landed.
    for (const f of batch.fills) {
      if (f.status === 'filled' && f.side === 'sell') tradedMints.add(f.mint);
    }

    // Pace check: behind the 20-coin guardrail pace, relax the entry bar.
    const elapsed = batch.slot - firstSlot;
    const relaxed = elapsed > PACE_SLOTS && tradedMints.size + state.positions.size < PACE_MIN_COINS;

    // Exits first: held positions whose curve moved (or that are simply stale).
    for (const mint of [...state.positions.keys()]) {
      if (orders.length >= caps.max_orders_per_batch) break;
      const holding = state.positions.get(mint);
      const curve = state.curves.get(mint);
      if (holding === undefined || curve === undefined || curve.complete) continue;
      const price = priceOf(curve);
      const reason = exitReason(mint, holding.token_amount, holding.cost_lamports, price, batch.slot);
      if (reason === null) continue;
      orders.push({
        side: 'sell',
        mint,
        token_amount: holding.token_amount,
        max_slippage_bps: SELL_SLIP_BPS,
      });
      free -= txFee;
      const s = mints.get(mint);
      if (s !== undefined) s.cooldownUntil = batch.slot + COOLDOWN_SLOTS;
      posMeta.delete(mint);
    }

    // Fresh entries, until the guardrail target is met — then hold cash.
    if (tradedMints.size + state.positions.size < TARGET_COINS) {
      let slots = caps.max_open_positions - state.committedPositionCount();
      for (const mint of touched) {
        if (orders.length >= caps.max_orders_per_batch || slots <= 0) break;
        if (tradedMints.size + state.positions.size >= TARGET_COINS) break;
        if (state.positions.has(mint)) continue;
        if ([...state.pending.values()].some((p) => p.order.side === 'buy' && p.order.mint === mint)) continue;
        const curve = state.curves.get(mint);
        const s = mints.get(mint);
        if (curve === undefined || curve.complete || s === undefined) continue;
        const price = priceOf(curve);
        const realSol = Number(curve.real_quote_reserves) / SOL;
        if (!entrySignal(s, price, realSol, batch.slot, relaxed)) continue;
        const cap = state.maxBuyLamports(mint);
        const want = BigInt(Math.floor(FIRST_BUY_SOL * SOL));
        const amount = want < cap ? want : cap;
        if (amount < BigInt(Math.floor(MIN_BUY_SOL * SOL))) continue;
        if (free < amount + txFee) continue;
        orders.push({ side: 'buy', mint, quote_lamports: amount, max_slippage_bps: BUY_SLIP_BPS });
        free -= amount + txFee;
        slots -= 1;
        s.entries += 1;
        posMeta.set(mint, { peakValueSol: Number(amount) / SOL, buySlot: batch.slot });
      }
    }

    return orders;
  },
});
