import {clean,          } from './bank.mjs';
                                                                           
                                                                                                                                                                            
export function parseRaceResult(html       ,raceId       ,entries        ,source       ,fetchedAt=new Date().toISOString())           {
 const area=html.split(/id="JS_CONTENTS_RESULT"[^>]*>/)[1]?.split('<!-- 結果・払戻金 End -->')[0];
 if(!area)throw Error('結果欄を読み取れませんでした');
 const base={raceId,finishes:[]            ,trifecta:[]                          ,source,fetchedAt};
 const table=area.match(/<table\b[^>]*class="result_table"[^>]*>([\s\S]*?)<\/table>/)?.[1];
 if(!table){
  const text=clean(area);
  if(/レース結果確定までお待ちください/.test(text))return {...base,status:'pending'};
  if(/開催中止|レース中止|競走不成立/.test(text))return {...base,status:'cancelled'};
  throw Error('結果の確定状態を確認できませんでした');
 }
 const finishes         =[];
 for(const row of table.matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/g)){
  const cells=[...row[1].matchAll(/<td\b([^>]*)>([\s\S]*?)<\/td>/g)];
  const num=cells.findIndex(c=>/class="num(?:\s|")/.test(c[1]));
  if(num<1)continue;
  const car=Number(clean(cells[num][2])),name=clean(cells.find(c=>/class="rider(?:\s|")/.test(c[1]))?.[2]??'').replace(/\s/g,'');
  const status=clean(cells[num-1][2]);const rank=/^[1-9]$/.test(status)?Number(status):null;
  const entry=entries.find(e=>e.car===car);
  if(!entry||entry.name.replace(/\s/g,'').normalize('NFKC')!==name||finishes.some(f=>f.car===car)||(!rank&&!/^(落|失|棄|欠|故|落車|失格|棄権|欠場|欠車|故障)$/.test(status)))throw Error('結果と出走選手の一致を確認できませんでした');
  finishes.push({car,name,rank,status});
 }
 if(!finishes.length||entries.some(e=>!e.absent&&!finishes.some(f=>f.car===e.car)))throw Error('全出走選手の結果を確認できませんでした');
 const trifecta                       =[];
 const refunds=area.match(/<table\b[^>]*class="refund_table"[^>]*>([\s\S]*?)<\/table>/)?.[1]??'';
 for(const dl of refunds.matchAll(/<dl\b[^>]*>([\s\S]*?)<\/dl>/g)){
  const combination=clean(dl[1].match(/<dt[^>]*>([\s\S]*?)<\/dt>/)?.[1]??'');
  const amount=clean(dl[1].match(/<dd[^>]*>([\s\S]*?)<\/dd>/)?.[1]??'').match(/^([\d,]+)円/);
  if(/^[1-9]-[1-9]-[1-9]$/.test(combination)&&amount&&new Set(combination.split('-')).size===3&&combination.split('-').every(c=>finishes.some(f=>f.car===Number(c)&&f.rank!==null&&f.rank<=3))){
   const yen=Number(amount[1].replaceAll(',',''));if(yen>0)trifecta.push({combination,yen});
  }
 }
 return {...base,status:'confirmed',finishes,trifecta};
}

// Compare ordered tickets after generation. Results never enter mark/formation inputs.
export function matchingResultTickets(result                ,raceId       ,tickets                               )         {
 if(!result||result.raceId!==raceId||result.status!=='confirmed')return [];
 let winners=result.trifecta.map(p=>p.combination);
 // A normal, unambiguous finish can be checked even if the payout is missing.
 // For dead heats, use the published winning combinations only.
 if(!winners.length){
  const places=[1,2,3].map(rank=>result.finishes.filter(f=>f.rank===rank));
  if(places.every(p=>p.length===1)&&new Set(places.map(p=>p[0].car)).size===3)winners=[places.map(p=>p[0].car).join('-')];
 }
 const winning=new Set(winners);
 return [...new Set(tickets.filter(t=>t.length===3&&new Set(t).size===3).map(t=>t.join('-')).filter(t=>winning.has(t)))];
}

