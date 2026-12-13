import { allRaceMarkets, raceCardSource } from './live.mjs';
import { clean } from './bank.mjs';

export const markets = {
  trifecta: '3rentan', trio: '3renpuku', exacta: '2shatan',
  quinella: '2shafuku', wide: 'wide', frameExacta: '2wakutan', frameQuinella: '2wakufuku',
};
const columns = [
  'score', 's_count', 'b_count', 'nige_count', 'makuri_count', 'sashi_count',
  'mark_count', 'first_count', 'second_count', 'third_count', 'outside_count',
  'win_rate', 'top2_rate', 'top3_rate',
];
const headings = '競走得点,S,B,逃,捲,差,マ,1着,2着,3着,着外,勝率,2連対率,3連対率';
const fail = (message) => { throw new Error(message); };
const cellText = (cell) => clean(cell?.[2] ?? '');
const numeric = (value, label, integer = false) => {
  if (!(integer ? /^\d+$/ : /^\d+(?:\.\d+)?$/).test(value)) fail(label + 'が未取得です');
  const number = Number(value);
  if (!Number.isFinite(number)) fail(label + 'が不正です');
  return number;
};

function cardTime(html, label, date) {
  const fields = [...html.matchAll(/<dt\b[^>]*>([\s\S]*?)<\/dt>\s*<dd\b[^>]*>([\s\S]*?)<\/dd>/gi)];
  const times = new Set(fields.filter((m) => clean(m[1]) === label).map((m) => clean(m[2])));
  const [time] = times;
  if (times.size !== 1 || !/^(?:[01]\d|2[0-3]):[0-5]\d$/.test(time)) fail(label + 'を確認できません');
  return date + 'T' + time + ':00+09:00';
}

export function cardDeadline(html, card) {
  return cardTime(html, '投票締切', card.date);
}

export function cardFeatures(html, card) {
  const roster = [...card.entries].sort((a, b) => a.car - b.car);
  if (![5, 6, 7, 9].includes(roster.length) || roster.some((e, i) => e.car !== i + 1 || e.absent)) {
    fail('欠場または対象外の車立てです');
  }
  const publishedLine = html.match(/<div class="line_position">([\s\S]*?)<\/div>/)?.[1] ?? '';
  if (/競り|せり|seriai/.test(publishedLine)) fail('競りを含む並びは計算できません');
  const lines = card.lines;
  if (!lines?.length || lines.flat().length !== roster.length || new Set(lines.flat()).size !== roster.length ||
      roster.some((entry) => !lines.flat().includes(entry.car))) fail('公開ラインを確認できません');
  if (!card.grade || !card.type) fail('開催グレードまたはレース種別が未取得です');
  const table = [...html.matchAll(/<table\b[^>]*class="racecard_table"[^>]*>([\s\S]*?)<\/table>/gi)]
    .find((m) => [...m[1].matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)].some((row) =>
      [...row[1].matchAll(/<th\b[^>]*>([\s\S]*?)<\/th>/gi)]
        .map((h) => clean(h[1]).replace(/\s/g, '')).slice(0, 14).join(',') === headings));
  if (!table) fail('出走表の成績14項目の列を確認できません');
  const stats = new Map();
  for (const row of table[1].matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)) {
    const cells = [...row[1].matchAll(/<td\b([^>]*)>([\s\S]*?)<\/td>/gi)];
    const num = cells.find((c) => /class="num(?:\s|")/.test(c[1]));
    const ix = cells.findIndex((c) => /class="rider(?:\s|")/.test(c[1]));
    if (!num || ix < 0) continue;
    const car = numeric(cellText(num), '車番', true);
    const entry = roster.find((e) => e.car === car);
    if (!entry || stats.has(car)) fail('出走表の車番が一致しません');
    const profile = cells[ix][2].match(/<span[^>]*class="home"[^>]*>([\s\S]*?)<\/span>/i);
    const parts = clean(profile?.[1] ?? '').split('/').map((part) => part.replace(/\s/g, ''));
    const name = clean(cells[ix][2].replace(profile?.[0] ?? '', '')).replace(/\s/g, '');
    const riderClass = cellText(cells[ix + 1]);
    const style = cellText(cells[ix + 2]);
    if (name !== entry.name || parts[0] !== entry.pref || Number(parts[2]?.replace(/期$/, '')) !== entry.term ||
        riderClass !== entry.class || !/^(?:[AS][123]|SS)$/.test(riderClass) || !/^[逃追両]$/.test(style)) {
      fail('選手照合または級班・脚質の確認に失敗しました');
    }
    const age = numeric(parts[1]?.replace(/歳$/, '') ?? '', '年齢', true);
    const gearCell = cells[ix + 3];
    // The public card labels an amended gear ratio with an explicit "after" value.
    const amended = [...(gearCell?.[2] ?? '').matchAll(/<span\b[^>]*class="after"[^>]*>([\s\S]*?)<\/span>/gi)];
    const gear = numeric(amended.length === 1 ? clean(amended[0][1]) : cellText(gearCell), 'ギヤ倍率');
    if (age <= 0 || gear <= 0) fail('選手プロフィールが不正です');
    const values = Object.fromEntries(columns.map((column, i) => [
      column, numeric(cellText(cells[ix + 4 + i]).replace(/%$/, ''), column, i > 0 && i < 11),
    ]));
    if (values.score <= 0 || [values.win_rate, values.top2_rate, values.top3_rate].some((n) => n > 100) ||
        values.win_rate > values.top2_rate || values.top2_rate > values.top3_rate) fail('選手成績が不正です');
    const index = lines.findIndex((line) => line.includes(car));
    stats.set(car, {
      car_no: car, player_name: name, prefecture: entry.pref, class: riderClass, style, age,
      term: entry.term, gear, ...values, line_id: index + 1,
      line_position: lines[index].indexOf(car) + 1, line_size: lines[index].length,
    });
  }
  if (stats.size !== roster.length) fail('全選手の出走表データを取得できません');
  const start = cardTime(html, '発走予定', card.date);
  const deadline = cardDeadline(html, card);
  if (Date.parse(start) <= Date.parse(deadline)) fail('発走時刻と締切時刻の関係が不正です');
  return {
    race: {
      race_date: card.date, track: card.track.normalize('NFKC'), meeting_grade: card.grade.normalize('NFKC'),
      race_no: card.no, race_type: card.type.normalize('NFKC'), start_time: start, deadline,
    },
    line: lines,
    entries: roster.map((e) => stats.get(e.car)),
  };
}

export function joinOdds(id, cardSource, board, mode = 'auto', features = cardFeatures(cardSource.text, cardSource.card)) {
  const { card, fetchedAt: cardAt } = cardSource;
  const end = Date.parse(features.race.deadline);
  const fetchedAt = Date.parse(board.fetchedAt);
  if (board.raceId !== id || Date.parse(board.deadline) !== end ||
      !(Date.parse(cardAt) <= fetchedAt)) fail('オッズの実取得時刻と締切を照合できません');
  if (board.entries.length !== card.entries.length || board.entries.some((r) =>
    r.absent || !card.entries.some((e) => e.car === r.car && e.key === r.key))) fail('オッズと出走表の選手が一致しません');
  const phase = mode === 'auto' ? (fetchedAt < end ? 'preclose' : 'final') : mode;
  if (phase === 'preclose' && fetchedAt >= end) fail('締切済みです。締切前の記録は新規作成できません');
  if (phase === 'final' && fetchedAt < end) fail('確定オッズはまだ公開されていません');
  const n = features.entries.length;
  const final_odds = {};
  const sources = {};
  for (const [kind, key] of Object.entries(markets)) {
    const market = board.markets[kind];
    if (n !== 9 && kind.startsWith('frame')) {
      if (Object.keys(market.quotes).length) fail('車立てと枠券の発売が矛盾しています');
      continue;
    }
    if (market.status !== 'available') fail(key + 'の全組番を取得できません');
    if (phase === 'final' && market.phase !== 'final') fail(key + 'の確定オッズを確認できません');
    if (phase === 'preclose' && (market.phase !== 'pre_race' ||
        !(Date.parse(market.observedAt) <= fetchedAt))) fail(key + 'の締切前の価格時点を確認できません');
    final_odds[key] = Object.fromEntries(Object.entries(market.quotes).map(([k, q]) => [k, [q.low, q.high]]));
    sources[key] = { observedAt: market.observedAt, fetchedAt: market.fetchedAt, url: market.source };
  }
  return {
    input: { race_id: id, features, final_odds, price_phase: phase },
    source: { cardAt, oddsAt: board.fetchedAt, cardUrl: card.url, markets: sources },
  };
}

export async function publicOddsInput(id, mode, source) {
  const cardSource = source ?? await raceCardSource(id);
  return joinOdds(id, cardSource, await allRaceMarkets(id), mode);
}

export async function precloseInput(id) {
  return publicOddsInput(id, 'preclose');
}

