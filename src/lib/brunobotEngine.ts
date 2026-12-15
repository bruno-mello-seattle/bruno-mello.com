import { Chess } from 'chess.js';
import * as ort from 'onnxruntime-web/wasm';
import { encodeBoard, encodeMove, SEQ_LEN } from './chessEncoding';

export const MODEL_URL =
  'https://huggingface.co/menander/brunobot-v3-onnx/resolve/main/brunobot-v3-int8.onnx';
const CACHE_NAME = 'brunobot-v3-onnx-cache-v1';
const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const ELO_OFFSET = 240.0; // Chess.com Rapid -> V3 Lichess Elo alignment

export interface TopMove {
  san: string;
  uci: string;
  prob: number;
}

export interface EvalResult {
  priors: Map<string, number>; // uci -> prob
  sanMap: Map<string, string>; // uci -> san
  valueStm: number; // [-1, 1] from side-to-move's perspective
  wdlWhite: [number, number, number]; // [whiteLoss, draw, whiteWin]
  topk: TopMove[];
}

export interface LoadProgress {
  phase: 'cache' | 'downloading' | 'initializing' | 'ready';
  loadedBytes: number;
  totalBytes: number;
  pct: number;
}

class MCTSNode {
  prior: number;
  visits = 0;
  valueSum = 0;
  children: Map<string, MCTSNode> = new Map();

  constructor(prior: number) {
    this.prior = prior;
  }

  qValue(): number {
    return this.visits > 0 ? this.valueSum / this.visits : 0;
  }
}

async function fetchModelBytes(onProgress?: (p: LoadProgress) => void): Promise<Uint8Array> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(MODEL_URL);
      if (cached) {
        onProgress?.({ phase: 'cache', loadedBytes: 1, totalBytes: 1, pct: 100 });
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch {
      // Cache API unavailable (e.g. private browsing) — fall through to network
    }
  }

  const resp = await fetch(MODEL_URL, { mode: 'cors' });
  if (!resp.ok) {
    throw new Error(`Failed to fetch model (HTTP ${resp.status})`);
  }

  const totalBytes = Number(resp.headers.get('content-length') || 42_749_997);
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onProgress?.({ phase: 'downloading', loadedBytes: buf.byteLength, totalBytes: buf.byteLength, pct: 100 });
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let loadedBytes = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loadedBytes += value.byteLength;
      const pct = Math.min(99, Math.round((100 * loadedBytes) / Math.max(1, totalBytes)));
      onProgress?.({ phase: 'downloading', loadedBytes, totalBytes, pct });
    }
  }

  const full = new Uint8Array(loadedBytes);
  let offset = 0;
  for (const ch of chunks) {
    full.set(ch, offset);
    offset += ch.byteLength;
  }

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        MODEL_URL,
        new Response(full.buffer, {
          headers: { 'Content-Type': 'application/octet-stream' },
        })
      );
    } catch {
      // Ignore quota/private-mode cache errors
    }
  }

  return full;
}

function softmax3(a: number, b: number, c: number): [number, number, number] {
  const m = Math.max(a, b, c);
  const ea = Math.exp(a - m);
  const eb = Math.exp(b - m);
  const ec = Math.exp(c - m);
  const s = ea + eb + ec;
  return [ea / s, eb / s, ec / s];
}

export class BrunoBotEngine {
  private session: ort.InferenceSession | null = null;

  get isReady(): boolean {
    return this.session !== null;
  }

  async init(onProgress?: (p: LoadProgress) => void): Promise<void> {
    if (this.session) return;
    ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    ort.env.wasm.numThreads = 1;

    const bytes = await fetchModelBytes(onProgress);
    onProgress?.({ phase: 'initializing', loadedBytes: bytes.byteLength, totalBytes: bytes.byteLength, pct: 100 });

    this.session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    onProgress?.({ phase: 'ready', loadedBytes: bytes.byteLength, totalBytes: bytes.byteLength, pct: 100 });
  }

  async evaluate(chess: Chess, chessComElo: number): Promise<EvalResult> {
    if (!this.session) throw new Error('BrunoBotEngine not initialized');

    const tokens = encodeBoard(chess);
    const lichessElo = Math.max(1000, Math.min(2600, chessComElo + ELO_OFFSET));
    const eloArr = new Float32Array([lichessElo]);

    const feeds: Record<string, ort.Tensor> = {
      tokens: new ort.Tensor('int64', tokens, [1, SEQ_LEN]),
      elo: new ort.Tensor('float32', eloArr, [1]),
      opp_elo: new ort.Tensor('float32', eloArr, [1]),
    };

    const outputs = await this.session.run(feeds);
    const polData = outputs.policy_logits.data as Float32Array;
    const wdlData = outputs.wdl_logits.data as Float32Array;

    const [pLoss, pDraw, pWin] = softmax3(wdlData[0], wdlData[1], wdlData[2]);
    const valueStm = pWin - pLoss;
    const turn = chess.turn();
    const wdlWhite: [number, number, number] =
      turn === 'w' ? [pLoss, pDraw, pWin] : [pWin, pDraw, pLoss];

    const legal = chess.moves({ verbose: true });
    const scored: { uci: string; san: string; logit: number }[] = [];
    const sanMap = new Map<string, string>();
    let maxLogit = -Infinity;

    for (const m of legal) {
      const uci = m.from + m.to + (m.promotion ?? '');
      const idx = encodeMove(uci, turn);
      const logit = polData[idx];
      if (logit > maxLogit) maxLogit = logit;
      scored.push({ uci, san: m.san, logit });
      sanMap.set(uci, m.san);
    }

    let sumExp = 0;
    const exps = scored.map((s) => {
      const e = Math.exp(s.logit - maxLogit);
      sumExp += e;
      return e;
    });

    const priors = new Map<string, number>();
    const ranked: TopMove[] = [];
    for (let i = 0; i < scored.length; i++) {
      const prob = exps[i] / Math.max(1e-12, sumExp);
      priors.set(scored[i].uci, prob);
      ranked.push({ san: scored[i].san, uci: scored[i].uci, prob });
    }
    ranked.sort((a, b) => b.prob - a.prob);

    return {
      priors,
      sanMap,
      valueStm,
      wdlWhite,
      topk: ranked.slice(0, 5),
    };
  }

  async pickMove(
    chess: Chess,
    chessComElo: number,
    sims: number,
    temperature = 0.0,
    cPuct = 1.5
  ): Promise<{ uci: string; san: string; topk: TopMove[]; wdlWhite: [number, number, number]; elapsedMs: number }> {
    const t0 = performance.now();
    const rootEval = await this.evaluate(chess, chessComElo);

    if (sims <= 0) {
      let chosen = rootEval.topk[0];
      if (temperature > 1e-3 && rootEval.priors.size > 1) {
        const entries = Array.from(rootEval.priors.entries());
        const weights = entries.map(([, p]) => Math.pow(Math.max(p, 1e-12), 1 / temperature));
        const total = weights.reduce((a, b) => a + b, 0);
        let r = Math.random() * total;
        let pickUci = entries[0][0];
        for (let i = 0; i < entries.length; i++) {
          r -= weights[i];
          if (r <= 0) {
            pickUci = entries[i][0];
            break;
          }
        }
        chosen = {
          uci: pickUci,
          san: rootEval.sanMap.get(pickUci) || pickUci,
          prob: rootEval.priors.get(pickUci) || 0,
        };
      }
      return {
        uci: chosen.uci,
        san: chosen.san,
        topk: rootEval.topk,
        wdlWhite: rootEval.wdlWhite,
        elapsedMs: Math.round(performance.now() - t0),
      };
    }

    // Async PUCT MCTS (yields every 2 sims so UI remains responsive)
    const root = new MCTSNode(1.0);
    for (const [uci, p] of rootEval.priors.entries()) {
      root.children.set(uci, new MCTSNode(p));
    }

    const simChess = new Chess(chess.fen());

    for (let s = 0; s < sims; s++) {
      let node = root;
      const path: MCTSNode[] = [node];
      let pushed = 0;

      while (node.children.size > 0) {
        const sqrtN = Math.sqrt(node.visits + 1);
        let bestScore = -1e9;
        let bestUci = '';
        let bestChild: MCTSNode | null = null;
        for (const [uci, ch] of node.children.entries()) {
          const u = -ch.qValue() + (cPuct * ch.prior * sqrtN) / (1 + ch.visits);
          if (u > bestScore) {
            bestScore = u;
            bestUci = uci;
            bestChild = ch;
          }
        }
        simChess.move({
          from: bestUci.slice(0, 2),
          to: bestUci.slice(2, 4),
          promotion: bestUci.length > 4 ? bestUci[4] : undefined,
        });
        pushed++;
        node = bestChild!;
        path.push(node);
      }

      let leafVal = 0.0;
      if (simChess.isCheckmate()) {
        leafVal = -1.0; // Side to move is checkmated
      } else if (simChess.isDraw() || simChess.isStalemate() || simChess.isInsufficientMaterial()) {
        leafVal = 0.0;
      } else {
        const ev = await this.evaluate(simChess, chessComElo);
        for (const [uci, p] of ev.priors.entries()) {
          node.children.set(uci, new MCTSNode(p));
        }
        leafVal = ev.valueStm;
      }

      let val = leafVal;
      for (let i = path.length - 1; i >= 0; i--) {
        path[i].visits += 1;
        path[i].valueSum += val;
        val = -val;
      }

      for (let k = 0; k < pushed; k++) {
        simChess.undo();
      }

      if ((s + 1) % 2 === 0) {
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }

    const items = Array.from(root.children.entries()).sort((a, b) => b[1].visits - a[1].visits);
    const totalV = Math.max(
      1,
      items.reduce((acc, [, ch]) => acc + ch.visits, 0)
    );
    const topk: TopMove[] = items.slice(0, 5).map(([uci, ch]) => ({
      uci,
      san: rootEval.sanMap.get(uci) || uci,
      prob: ch.visits / totalV,
    }));

    let pickUci = items[0][0];
    if (temperature > 1e-3 && items.length > 1) {
      const weights = items.map(([, ch]) => Math.pow(Math.max(ch.visits, 0), 1 / temperature));
      const total = weights.reduce((a, b) => a + b, 0);
      if (total > 0) {
        let r = Math.random() * total;
        for (let i = 0; i < items.length; i++) {
          r -= weights[i];
          if (r <= 0) {
            pickUci = items[i][0];
            break;
          }
        }
      }
    }

    return {
      uci: pickUci,
      san: rootEval.sanMap.get(pickUci) || pickUci,
      topk,
      wdlWhite: rootEval.wdlWhite,
      elapsedMs: Math.round(performance.now() - t0),
    };
  }
}
