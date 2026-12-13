import {clean,          } from './bank.mjs';
                                                                                                                                         
export function parseLines(html       ,entries        )                {
 const fragment=html.match(/<div class="line_position">([\s\S]*?)<\/div>/)?.[1];if(!fragment)return null;
 const lines           =[];let line         =[];
 for(const m of fragment.matchAll(/<span class="icon_p([^\"]*)">([\s\S]*?)(?=<span class="icon_p|$)/g)){
  if(m[1].includes('space')){if(line.length){lines.push(line);line=[];}continue;}
  const bike=m[2].match(/class="p00([1-9])"/);if(bike)line.push(Number(bike[1]));
 }
 if(line.length)lines.push(line);const flat=lines.flat();const active=entries.filter(e=>!e.absent).map(e=>e.car);
 return active.length>0&&flat.length===active.length&&new Set(flat).size===active.length&&active.every(b=>flat.includes(b))?lines:null;
}
export function parseMarket(html       ,date       ,source       ,fetchedAt=new Date().toISOString())       {
 const odds                      ={};const area=html.split('id="JS_ODDSCONTENTS_3rentan"')[1]?.split('<!-- 3連単オッズ表 End -->')[0]||'';
 for(const table of area.matchAll(/<table\b[^>]*>([\s\S]*?)<\/table>/g)){
  const a=Number(table[1].match(/<span class="number">([1-9])<\/span>/)?.[1]);if(!a)continue;
  const rows=[...table[1].matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/g)];
  const header=rows.find(r=>/rowspan="2"/.test(r[1]));if(!header)continue;
  const second=[...header[1].matchAll(/<th class="n([1-9])"/g)].map(x=>Number(x[1]));
  for(const row of rows){const third=Number(row[1].match(/^\s*<th class="n([1-9])"/ )?.[1]);if(!third)continue;
   const cells=[...row[1].matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/g)];if(cells.length!==second.length)continue;
   cells.forEach((cell,i)=>{const b=second[i],v=Number(clean(cell[1]).replaceAll(',',''));if(new Set([a,b,third]).size===3&&Number.isFinite(v)&&v>=1)odds[`${a}-${b}-${third}`]=v;});
  }
 }
 const observed=html.match(/id="JS_ODDSSTATUS_3rentan"[\s\S]*?<p class="time">(\d{4})\/(\d{2})\/(\d{2})\s+(\d{2}):(\d{2})現在/);
 const observedAt=observed?`${observed[1]}-${observed[2]}-${observed[3]}T${observed[4]}:${observed[5]}:00+09:00`:null;
 const d=html.match(/<dt class="bet">投票締切<\/dt>\s*<dd>(\d{2}:\d{2})<\/dd>/);
 return {odds,observedAt,fetchedAt,deadline:d?`${date}T${d[1]}:00+09:00`:null,source};
}

