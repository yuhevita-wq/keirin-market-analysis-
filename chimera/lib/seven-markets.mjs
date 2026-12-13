import {clean,                    } from './bank.mjs';
import {parseMarket} from './race-details.mjs';
import {parseRaceResult,               } from './race-result.mjs';

export const BET_KINDS=['trifecta','trio','exacta','quinella','wide','frameExacta','frameQuinella']         ;
                                             
export const BET_LABELS                       ={trifecta:'3連単',trio:'3連複',exacta:'2車単',quinella:'2車複',wide:'ワイド',frameExacta:'2枠単',frameQuinella:'2枠複'};
export const BET_SECTIONS                       ={trifecta:'3rentan',trio:'3renhuku',exacta:'2shatan',quinella:'2shahuku',wide:'wide',frameExacta:'2wakutan',frameQuinella:'2wakuhuku'};
                                           
                                                                                   
                                                                                                                                                                                                                  
                                                                                                                                                                                  
                                                                                                                                                                                                                 
                                                                                                                                                                        
                                                                                  
export function unavailableSevenMarkets(race     ,entries        ,message       ,fetchedAt=new Date().toISOString())             {
 const source=race.url??`https://keirin.kdreams.jp/kaisai/${race.date.replaceAll('-','/')}/`,markets={}                           ;
 for(const kind of BET_KINDS)markets[kind]={kind,status:'failed',quotes:{},expected:null,observedAt:null,fetchedAt,source,phase:'unknown',message};
 return {raceId:race.id,entries,frameByCar:{},deadline:null,fetchedAt,source,markets};
}
const unordered=(kind        )=>['trio','quinella','wide','frameQuinella'].includes(kind);
export function ticketKey(kind        ,values                  )            {
 const size=kind==='trifecta'||kind==='trio'?3:2,frame=kind.startsWith('frame');
 if(values.length!==size||values.some(n=>!Number.isInteger(n)||n<1||n>(frame?6:9)))return null;
 if(!frame&&new Set(values).size!==size)return null;
 return (unordered(kind)?[...values].sort((a,b)=>a-b):values).join('-');
}
export function dedupeVehicleTickets(tickets                )                {
 const out=new Map                      ();
 for(const t of tickets){const key=ticketKey(t.kind,t.key.split('-').map(Number));if(!key||!Number.isInteger(t.unit)||t.unit<100||t.unit%100)throw Error('券種・組番・投資額を確認してください');const id=`${t.kind}:${key}`,old=out.get(id);if(old&&old.unit!==t.unit)throw Error('重複組番の投資額が異なります');out.set(id,{...t,key,signals:[...new Set([...(old?.signals??[]),...(t.signals??[])])]});}
 return [...out.values()].sort((a,b)=>BET_KINDS.indexOf(a.kind)-BET_KINDS.indexOf(b.kind)||a.key.localeCompare(b.key));
}
export function quoteValue(html       )           {
 const s=clean(html).replace(/[\s,]/g,'').replace(/[〜~]/g,'～');
 if(!/^\d+(?:\.\d+)?(?:～\d+(?:\.\d+)?)?$/.test(s))return null;
 const [low,high=low]=s.split('～').map(Number);return Number.isFinite(low)&&Number.isFinite(high)&&low>=1&&high>=low?{low,high}:null;
}
// Use the published frame cells, including rowspans. Never guess from field size.
export function parseFrames(html       ,entries        )                      {
 const candidates                        =[];
 for(const table of html.matchAll(/<table\b[^>]*>([\s\S]*?)<\/table>/g)){
  if(!/class="bracket(?:\s|")/.test(table[1]))continue;
  const map                      ={};let frame=0,remaining=0;
  for(const row of table[1].matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/g)){
   const bracket=row[1].match(/<td\b([^>]*class="bracket[^>]*|[^>]*class="[^"]*\bbracket\b[^>]*?)>([\s\S]*?)<\/td>/);
   if(bracket){frame=Number(clean(bracket[2]));remaining=Number(bracket[1].match(/rowspan="(\d+)"/)?.[1]??1);}
   const num=row[1].match(/<td\b[^>]*class="num(?:\s[^"]*)?"[^>]*>([\s\S]*?)<\/td>/);
   if(num&&remaining>0){const car=Number(clean(num[1]));if(entries.some(e=>e.car===car)&&frame>=1&&frame<=6)map[car]=frame;remaining--;}
  }
  if(Object.keys(map).length)candidates.push(map);
 }
 const first=candidates.find(m=>entries.every(e=>m[e.car]));if(!first)return {};
 return candidates.some(m=>Object.keys(m).some(c=>first[Number(c)]!==m[Number(c)]))?{}:first;
}
function expectedKeys(kind        ,entries        ,frames                      )                 {
 const cars=entries.filter(e=>!e.absent).map(e=>e.car),keys=new Set        ();
 if(kind.startsWith('frame')&&cars.some(c=>!frames[c]))return null;
 for(const a of cars)for(const b of cars){if(a===b)continue;
  if(kind==='trifecta'||kind==='trio'){for(const c of cars)if(c!==a&&c!==b)keys.add(ticketKey(kind,[a,b,c]) );}
  else keys.add(ticketKey(kind,kind.startsWith('frame')?[frames[a],frames[b]]:[a,b]) );
 }return keys;
}
function fragment(html       ,id       ){return html.split(`id="JS_ODDSCONTENTS_${id}"`)[1]?.split(/<!-- [^>]*オッズ表 End -->/)[0]??'';}
function canonicalRaceId(html       ){const tag=[...html.matchAll(/<link\b[^>]*>/gi)].find(m=>/\brel=["']canonical["']/i.test(m[0]))?.[0];return tag?.match(/\bhref=["'][^"']*\/racedetail\/(\d{16})\//i)?.[1]??null;}
function tableQuotes(area       ,kind        )                     {
 const quotes                     ={};
 const add=(values         ,q           )=>{const k=ticketKey(kind,values);if(k&&q){if(quotes[k]&&(quotes[k].low!==q.low||quotes[k].high!==q.high))throw Error('同一組番のオッズが矛盾しています');quotes[k]=q;}};
 for(const t of area.matchAll(/<table\b[^>]*class="odds_table"[^>]*>([\s\S]*?)<\/table>/g)){
  const rows=[...t[1].matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/g)].map(x=>x[1]);
  if(kind==='trio'){
   const a=Number(clean(rows[0]??''));let b=0;
   for(const r of rows.slice(1)){const th=[...r.matchAll(/<th\b([^>]*)>([\s\S]*?)<\/th>/g)];if(th.length>1)b=Number(clean(th[0][2]));const c=Number(clean(th.at(-1)?.[2]??''));const q=r.match(/<td\b[^>]*>([\s\S]*?)<\/td>/);if(a&&b&&c)add([a,b,c],q?quoteValue(q[1]):null);}
  }else{
   const header=rows.find(r=>/rowspan="2"/.test(r));if(!header)continue;
   const columns=[...header.matchAll(/<th\b[^>]*class="(?:n[1-9]|bracket)"[^>]*>([\s\S]*?)<\/th>/g)].map(x=>Number(clean(x[1])));
   for(const r of rows){const row=Number(clean(r.match(/^\s*<th\b[^>]*class="(?:n[1-9]|bracket)"[^>]*>([\s\S]*?)<\/th>/)?.[1]??''));if(!row)continue;
    const cells=[...r.matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/g)];if(cells.length!==columns.length)continue;
    cells.forEach((c,i)=>add([columns[i],row],quoteValue(c[1])));
   }
  }
 }return quotes;
}
export function parseSevenMarkets(html       ,race     ,entries        ,source       ,fetchedAt=new Date().toISOString())             {
 const title=clean(html.match(/<title>([\s\S]*?)<\/title>/)?.[1]??'').normalize('NFKC');
 if(!title.includes(race.track)||!title.includes(`${race.no}R`))throw Error('全券種オッズと指定レースの一致を確認できませんでした');
 const canonical=canonicalRaceId(html);if(canonical&&canonical!==race.id)throw Error('レースIDが一致しません');
 const frameByCar=parseFrames(html,entries),deadlineTime=html.match(/<dt class="bet">投票締切<\/dt>\s*<dd>(\d{2}:\d{2})<\/dd>/)?.[1],deadline=deadlineTime?`${race.date}T${deadlineTime}:00+09:00`:null;
 const final=/class="icon_confirmed"[^>]*>\s*確定オッズ/.test(html),markets={}                           ;
 for(const kind of BET_KINDS){const id=BET_SECTIONS[kind],area=fragment(html,id),statusArea=html.split(`id="JS_ODDSSTATUS_${id}"`)[1]?.split('</div>')[0]??'',tm=statusArea.match(/(\d{4})\/(\d{2})\/(\d{2})\s+(\d{2}):(\d{2})現在/),observedAt=tm?`${tm[1]}-${tm[2]}-${tm[3]}T${tm[4]}:${tm[5]}:00+09:00`:null;
  const empty            ={kind,status:'not_acquired',quotes:{},expected:null,observedAt,fetchedAt,source,phase:final?'final':deadline&&observedAt&&Date.parse(observedAt)<Date.parse(deadline)&&Date.parse(fetchedAt)<Date.parse(deadline)?'pre_race':'unknown',message:'オッズ未取得'};
  const disabled=kind.startsWith('frame')&&new RegExp(`<span class="disabled">${BET_LABELS[kind]}</span>`).test(html);
  const explicitlyNotOffered=disabled||/未発売|発売なし|発売対象外/.test(clean(area+' '+statusArea))||(kind.startsWith('frame')&&/枠券[\s\S]{0,100}未発売/.test(clean(html)));
  if(explicitlyNotOffered){markets[kind]={...empty,status:'not_offered',message:'公式表示：未発売'};continue;}
  try{
   const parsed=kind==='trifecta'?Object.fromEntries(Object.entries(parseMarket(html,race.date,source,fetchedAt).odds).map(([k,v])=>[k,{low:v,high:v}])):tableQuotes(area,kind),expected=expectedKeys(kind,entries,frameByCar);
   const quotes=Object.fromEntries(Object.entries(parsed).filter(([k])=>expected?.has(k)??!kind.startsWith('frame'))),count=Object.keys(quotes).length;
   markets[kind]={...empty,quotes,expected:expected?.size??null,status:count?(expected&&count===expected.size?'available':'partial'):area?'not_acquired':'not_acquired',message:count?`${count}組取得${expected?` / ${expected.size}組`:''}`:'発売可否またはオッズを確認できません'};
  }catch{markets[kind]={...empty,status:'failed',message:'オッズ表の整合性確認に失敗しました'};}
 }return {raceId:race.id,entries,frameByCar,deadline,fetchedAt,source,markets};
}
// Expand the official refund table's rowspans; do not confuse car/frame payouts.
function refundGrid(table       ){const grid                              =[];const spans=new Map                                                     ();
 for(const row of table.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/g)){const cells                            =[];for(const [col,s]of spans){cells[col]=s.cell;if(--s.left===0)spans.delete(col);}let i=0;
  for(const m of row[1].matchAll(/<(?:th|td)\b([^>]*)>([\s\S]*?)<\/(?:th|td)>/g)){while(cells[i])i++;const cell={html:m[2],text:clean(m[2]).replace(/\s/g,'')},wide=Number(m[1].match(/colspan="(\d+)"/)?.[1]??1),high=Number(m[1].match(/rowspan="(\d+)"/)?.[1]??1);for(let n=0;n<wide;n++){cells[i]=cell;if(high>1)spans.set(i,{cell,left:high-1});i++;}}
  grid.push(cells);
 }return grid;
}
export function parseSevenResult(html       ,raceId       ,entries        ,source       ,fetchedAt=new Date().toISOString())            {
 const canonical=canonicalRaceId(html);if(canonical&&canonical!==raceId)throw Error('結果のレースIDが一致しません');
 const result=parseRaceResult(html,raceId,entries,source,fetchedAt),markets={}                          ;
 for(const kind of BET_KINDS)markets[kind]={status:result.status==='pending'?'pending':result.status==='cancelled'?'cancelled':'unavailable',payouts:[],refundCars:[],refundFrames:[],allRefund:result.status==='cancelled'};
 const area=html.split(/id="JS_CONTENTS_RESULT"[^>]*>/)[1]?.split('<!-- 結果・払戻金 End -->')[0]??'',table=area.match(/<table\b[^>]*class="refund_table"[^>]*>([\s\S]*?)<\/table>/)?.[1]??'';
 for(const row of refundGrid(table))for(let i=0;i<row.length;i++){
  const label=row[i]?.text;let kind             =null,target=row[i+2];
  if(label==='ワイド'){kind='wide';target=row[i+1];}
  else if(['2枠連','2車連','3連勝'].includes(label)){const mode=row[i+1]?.text;kind=label==='2枠連'?(mode==='単'?'frameExacta':mode==='複'?'frameQuinella':null):label==='2車連'?(mode==='単'?'exacta':mode==='複'?'quinella':null):(mode==='単'?'trifecta':mode==='複'?'trio':null);
   if(/未発売/.test(mode??'')){for(const k of label==='2枠連'?['frameExacta','frameQuinella']         :label==='2車連'?['exacta','quinella']         :['trifecta','trio']         )markets[k].status='not_offered';}
  }
  if(!kind||!target)continue;
  const payouts                          =[];
  for(const dl of target.html.matchAll(/<dl\b[^>]*>([\s\S]*?)<\/dl>/g)){const raw=clean(dl[1].match(/<dt[^>]*>([\s\S]*?)<\/dt>/)?.[1]??'').replace(/\s/g,''),amount=clean(dl[1].match(/<dd[^>]*>([\s\S]*?)<\/dd>/)?.[1]??'').match(/^([\d,]+)円/),key=ticketKey(kind,raw.split(/[=−-]/).map(Number));if(key&&amount){const yen=Number(amount[1].replaceAll(',',''));if(Number.isSafeInteger(yen)&&yen>0)payouts.push({key,yen});}}
  if(payouts.length)markets[kind]={...markets[kind],status:'confirmed',payouts:[...new Map(payouts.map(p=>[p.key,p])).values()]};
  else if(/未発売/.test(target.text))markets[kind].status='not_offered';
  else if(/全返還|全額返還/.test(target.text))markets[kind]={...markets[kind],status:'cancelled',allRefund:true};
  else if(/特払/.test(target.text)){const amount=target.text.match(/([\d,]+)円/);if(amount)markets[kind]={...markets[kind],status:'confirmed',specialYen:Number(amount[1].replaceAll(',',''))};}
 }
 // Car withdrawals are refunded only where explicitly present in the result.
 const refundCars=[...new Set([...result.finishes.filter(f=>/^(欠|欠車|欠場)$/.test(f.status)).map(f=>f.car),...entries.filter(e=>e.absent).map(e=>e.car)])];
 for(const kind of BET_KINDS)markets[kind].refundCars=refundCars;
 const frames=parseFrames(html,entries),refundFrames=[...new Set(Object.values(frames))].filter(frame=>entries.filter(e=>frames[e.car]===frame).every(e=>refundCars.includes(e.car)));
 for(const kind of ['frameExacta','frameQuinella']         )markets[kind].refundFrames=refundFrames;
 return {raceId,status:result.status,finishes:result.finishes,markets,source,fetchedAt};
}
export function settleVehicleTickets(tickets                ,result                 ,raceId       ){
 const unique=dedupeVehicleTickets(tickets),rows=unique.map(t=>{const market=result?.raceId===raceId?result.markets[t.kind]:null,values=t.key.split('-').map(Number),refund=!!market&&(market.allRefund||(!t.kind.startsWith('frame')&&values.some(c=>market.refundCars.includes(c)))||(t.kind.startsWith('frame')&&values.some(f=>market.refundFrames.includes(f))));
  const known=refund||!!market&&market.status==='confirmed',winner=market?.payouts.find(p=>p.key===t.key),paid=known?(refund?t.unit:(market?.specialYen??winner?.yen??0)*t.unit/100):null;
  return {...t,stake:t.unit,paid,profit:paid===null?null:paid-t.unit,status:refund?'refunded':!known?'unresolved':winner?'hit':'miss'};
 });
 const unresolved=rows.filter(r=>r.paid===null).length,stake=rows.reduce((n,r)=>n+r.stake,0),paid=unresolved?null:rows.reduce((n,r)=>n+(r.paid??0),0);
 return {rows,stake,paid,profit:paid===null?null:paid-stake,roi:paid===null||!stake?null:100*paid/stake,unresolved,byKind:BET_KINDS.map(kind=>({kind,stake:rows.filter(r=>r.kind===kind).reduce((s,r)=>s+r.stake,0),paid:rows.some(r=>r.kind===kind&&r.paid===null)?null:rows.filter(r=>r.kind===kind).reduce((s,r)=>s+(r.paid??0),0)}))};
}
// A portfolio containing overlapping winning events (wide/mixed markets) does
// not have one "synthetic odds". This value is valid only for exclusive outcomes.
export function exclusiveSynthetic(kind        ,quotes        )           {
 if(kind==='wide'||!quotes.length||quotes.some(q=>q.low<=0))return null;
 return {low:1/quotes.reduce((s,q)=>s+1/q.low,0),high:1/quotes.reduce((s,q)=>s+1/q.high,0)};
}

