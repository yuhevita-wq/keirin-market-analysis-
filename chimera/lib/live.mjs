import {parseLines} from './race-details.mjs';
import {parseSevenMarkets,parseSevenResult} from './seven-markets.mjs';
import {parseDaily,parseEntries,validDate,dateFromId,         } from './bank.mjs';
const dailyCache=new Map                                ();
async function html(url       ){const res=await fetch(url,{cache:'no-store',headers:{'User-Agent':'Mozilla/5.0 (compatible; HaruqRiderBank/1.0)','Accept-Language':'ja'},signal:AbortSignal.timeout(25000)});if(!res.ok)throw Error(`出走表の取得先からエラーが返りました (${res.status})`);const text=await res.text();if(text.length>2_000_000)throw Error('出走表のサイズが上限を超えました');return text;}
export async function daily(date       ){
 if(!validDate(date))throw Error('日付が不正です');
 const cached=dailyCache.get(date);if(cached&&Date.now()-cached.at<120000)return cached.rows;
 const rows=parseDaily(await html(`https://keirin.kdreams.jp/kaisai/${date.replaceAll('-','/')}/`),date);
 if(dailyCache.size>8)dailyCache.clear();dailyCache.set(date,{at:Date.now(),rows});return rows;
}
export async function raceCardSource(id       ){
 if(!/^\d{16}$/.test(id))throw Error('16桁のレースIDを指定してください');
 const date=dateFromId(id);const rows=await daily(date);const r=rows.find(x=>x.id===id);
 if(!r?.url)throw Error('指定レースが公開出走表に見つかりませんでした');
 const text=await html(r.url),fetchedAt=new Date().toISOString(),title=cleanTitle(text);
 if(!title.includes(r.track)||!title.includes(`${r.no}R`))throw Error('出走表と指定レースの一致を確認できませんでした');
 const entries=parseEntries(text,id);
 return {card:{...r,entries,lines:parseLines(text,entries)},text,fetchedAt};
}
export async function raceCard(id       ){
 return (await raceCardSource(id)).card;
}
function cleanTitle(text       ){return text.match(/<title>([\s\S]*?)<\/title>/i)?.[1]?.normalize('NFKC')||'';}

export async function allRaceMarkets(id       ){
 if(!/^\d{16}$/.test(id))throw Error('16桁のレースIDを指定してください');
 const race=(await daily(dateFromId(id))).find(r=>r.id===id);
 if(!race?.url)throw Error('指定レースが公開オッズに見つかりませんでした');
 const url=new URL(race.url);url.searchParams.set('pageType','odds');url.searchParams.set('kakeshikiType','3rentan');
 const text=await html(url.toString());return parseSevenMarkets(text,race,parseEntries(text,id),url.toString());
}
export async function allRaceResults(id       ){
 if(!/^\d{16}$/.test(id))throw Error('16桁のレースIDを指定してください');
 const race=(await daily(dateFromId(id))).find(r=>r.id===id);
 if(!race?.url)throw Error('指定レースが公開結果に見つかりませんでした');
 const text=await html(race.url),title=cleanTitle(text);
 if(!title.includes(race.track)||!title.includes(`${race.no}R`))throw Error('結果と指定レースの一致を確認できませんでした');
 return parseSevenResult(text,id,parseEntries(text,id),race.url);
}


