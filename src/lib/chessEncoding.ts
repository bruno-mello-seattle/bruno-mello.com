import { Chess } from 'chess.js';

export const SEQ_LEN = 69;
export const INPUT_VOCAB_SIZE = 24;

const CASTLE_OFF = 13;
const CASTLE_ON = 14;
const EP_NONE = 15;

const FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] as const;

const PIECE_TYPE_NUM: Record<string, number> = {
  p: 1,
  n: 2,
  b: 3,
  r: 4,
  q: 5,
  k: 6,
};

function sqToName(sq: number): string {
  return FILES[sq & 7] + String((sq >> 3) + 1);
}

function nameToSq(name: string): number {
  const f = name.charCodeAt(0) - 97; // 'a' = 97
  const r = name.charCodeAt(1) - 49; // '1' = 49
  return r * 8 + f;
}

/** Vertical rank mirror: a1 (0) <-> a8 (56), identical to python-chess chess.square_mirror. */
export function mirrorSquare(sq: number): number {
  return sq ^ 56;
}

function buildVocab(): { idxToMove: string[]; moveToIdx: Map<string, number> } {
  const idxToMove: string[] = [];
  const moveToIdx = new Map<string, number>();

  const add = (fSq: number, tSq: number, promo?: string) => {
    const uci = sqToName(fSq) + sqToName(tSq) + (promo ?? '');
    moveToIdx.set(uci, idxToMove.length);
    idxToMove.push(uci);
  };

  for (let fSq = 0; fSq < 64; fSq++) {
    const ff = fSq & 7;
    const fr = fSq >> 3;
    for (let tSq = 0; tSq < 64; tSq++) {
      if (fSq === tSq) continue;
      const tf = tSq & 7;
      const tr = tSq >> 3;
      const df = Math.abs(tf - ff);
      const dr = Math.abs(tr - fr);

      const isQueenMove = df === 0 || dr === 0 || df === dr;
      const isKnightMove = (df === 1 && dr === 2) || (df === 2 && dr === 1);
      if (!isQueenMove && !isKnightMove) continue;

      add(fSq, tSq);

      if (fr === 6 && tr === 7 && df <= 1) {
        for (const promo of ['q', 'n', 'b', 'r']) {
          add(fSq, tSq, promo);
        }
      }
    }
  }
  return { idxToMove, moveToIdx };
}

export const { idxToMove: IDX_TO_MOVE, moveToIdx: MOVE_TO_IDX } = buildVocab();
export const NUM_MOVES = IDX_TO_MOVE.length;

/** Convert a board UCI move (e.g. 'e7e5', 'a2a1q') to canonical side-to-move move index. */
export function encodeMove(uci: string, turn: 'w' | 'b'): number {
  const fSq = nameToSq(uci.slice(0, 2));
  const tSq = nameToSq(uci.slice(2, 4));
  const promo = uci.length > 4 ? uci[4].toLowerCase() : '';
  const cf = turn === 'b' ? mirrorSquare(fSq) : fSq;
  const ct = turn === 'b' ? mirrorSquare(tSq) : tSq;
  const cuci = sqToName(cf) + sqToName(ct) + promo;
  const idx = MOVE_TO_IDX.get(cuci);
  if (idx === undefined) {
    throw new Error(`Move not in vocab: ${uci} (canonical=${cuci}, turn=${turn})`);
  }
  return idx;
}

/** Convert canonical move index back to board UCI string. */
export function decodeMove(idx: number, turn: 'w' | 'b'): string {
  const cuci = IDX_TO_MOVE[idx];
  if (turn === 'w') return cuci;
  const cf = nameToSq(cuci.slice(0, 2));
  const ct = nameToSq(cuci.slice(2, 4));
  const promo = cuci.length > 4 ? cuci[4] : '';
  return sqToName(mirrorSquare(cf)) + sqToName(mirrorSquare(ct)) + promo;
}

/** Encode a chess.js Chess instance into a canonical BigInt64Array[69] matching chess_encoding.py. */
export function encodeBoard(chess: Chess): BigInt64Array {
  const fen = chess.fen();
  const parts = fen.split(' ');
  const placement = parts[0];
  const turn = parts[1] as 'w' | 'b';
  const castling = parts[2];
  const ep = parts[3];

  const flip = turn === 'b';
  const tokens = new BigInt64Array(SEQ_LEN); // zero-initialized

  // FEN ranks go 8 -> 1 (rank index 7 -> 0)
  const ranks = placement.split('/');
  for (let rIdx = 0; rIdx < 8; rIdx++) {
    const rank = 7 - rIdx;
    let file = 0;
    for (const ch of ranks[rIdx]) {
      if (ch >= '1' && ch <= '8') {
        file += ch.charCodeAt(0) - 48;
      } else {
        const isWhite = ch >= 'A' && ch <= 'Z';
        const isMine = (turn === 'w' && isWhite) || (turn === 'b' && !isWhite);
        const pNum = PIECE_TYPE_NUM[ch.toLowerCase()];
        const sq = rank * 8 + file;
        const csq = flip ? mirrorSquare(sq) : sq;
        tokens[csq] = BigInt(isMine ? pNum : pNum + 6);
        file++;
      }
    }
  }

  // Castling rights: [my_K, my_Q, opp_K, opp_Q]
  const myK = turn === 'w' ? castling.includes('K') : castling.includes('k');
  const myQ = turn === 'w' ? castling.includes('Q') : castling.includes('q');
  const oppK = turn === 'w' ? castling.includes('k') : castling.includes('K');
  const oppQ = turn === 'w' ? castling.includes('q') : castling.includes('Q');

  tokens[64] = BigInt(myK ? CASTLE_ON : CASTLE_OFF);
  tokens[65] = BigInt(myQ ? CASTLE_ON : CASTLE_OFF);
  tokens[66] = BigInt(oppK ? CASTLE_ON : CASTLE_OFF);
  tokens[67] = BigInt(oppQ ? CASTLE_ON : CASTLE_OFF);

  // En passant file — note python-chess board.ep_square is set whenever FEN has an EP target square
  // (chess.js only keeps EP in FEN when a legal EP capture exists, or from FEN input).
  if (ep !== '-' && ep.length === 2) {
    const epFile = ep.charCodeAt(0) - 97;
    tokens[68] = BigInt(EP_NONE + 1 + epFile);
  } else {
    tokens[68] = BigInt(EP_NONE);
  }

  return tokens;
}
