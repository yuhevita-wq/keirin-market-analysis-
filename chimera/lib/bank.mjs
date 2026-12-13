export function clean(s       ){return s.replace(/<[^>]*>/g,' ').replace(/&#(\d+);/g,(_,n)=>String.fromCodePoint(Number(n))).replace(/&#x([a-f\d]+);/gi,(_,n)=>String.fromCodePoint(parseInt(n,16))).replace(/&nbsp;/g,' ').replace(/&amp;/g,'&').replace(/&quot;/g,'"').replace(/\s+/g,' ').normalize('NFKC').trim();}
export function validDate(date       ){return /^20\d{2}-\d{2}-\d{2}$/.test(date)&&!Number.isNaN(Date.parse(date))&&new Date(date+'T00:00:00Z').toISOString().slice(0,10)===date;}
export function dateFromId(id       ){if(!/^\d{16}$/.test(id))throw Error('レースIDが不正です');const n=Number(id.slice(10,12));if(n<1||n>7)throw Error('開催日目が不正です');const d=new Date(`${id.slice(2,6)}-${id.slice(6,8)}-${id.slice(8,10)}T00:00:00Z`);d.setUTCDate(d.getUTCDate()+n-1);return d.toISOString().slice(0,10);}
export function parseDaily(html       ,date       )       {
 if(/緊急メンテナンス中|<title>\s*DERUCA\s*<\/title>/i.test(html)){
  throw Error('楽天Kドリームスがメンテナンス中です。再開後に開催レースを再取得してください。');
 }
 const found=new Map             ();const grades=new Map               ();for(const m of html.matchAll(/href="#k(\d+)"[^>]*>([\s\S]*?)<\/a>/gi)){const g=clean(m[2]).match(/(?:GP|G[1-3]|F[12])/)?.[0];if(g)grades.set(m[1],g);}
 const sections=html.split(/<div[^>]*class="kaisai-list"[^>]*>/i).slice(1);
 for(const section of sections){
  const header=section.split('</h3>')[0];
  const session        =/icon_status\s+morning/.test(header)?'morning':/icon_status\s+s3/.test(header)?'midnight':/icon_status\s+s2/.test(header)?'night':'day';
  const track=clean(section.match(/<span[^>]*class="velodrome"[^>]*>([\s\S]*?)<\/span>/i)?.[1]||'');

  for(const table of section.matchAll(/<table\b[^>]*>([\s\S]*?)<\/table>/gi)){
   const rows=[...table[1].matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)];let labels         =[];
   for(const row of rows){
    if(/class="name[\s"]/i.test(row[1])){labels=[];for(const cell of row[1].matchAll(/<td\b([^>]*)>([\s\S]*?)<\/td>/gi)){const n=Number(cell[1].match(/colspan="(\d+)"/)?.[1]||1);for(let i=0;i<n;i++)labels.push(clean(cell[2]));}continue;}
    if(!labels.length)continue;
    const cells=[...row[1].matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/gi)];
    cells.forEach((cell,index)=>{const match=cell[1].match(/href="(https:\/\/keirin\.kdreams\.jp\/[a-z]+\/racedetail\/(\d{16})\/)[^"]*"/);if(!match)return;const id=match[2];if(dateFromId(id)!==date)return;const type=labels[index]||'';if(!track||!type||/ガールズ|女子|L級/.test(type))return;found.set(id,{id,date,track,type,day:Number(id.slice(10,12)),grade:grades.get(id.slice(0,2))||'',no:Number(id.slice(-2)),source:'live',session,url:match[1]});});
   }
  }
 }
 return [...found.values()].sort((a,b)=>a.track.localeCompare(b.track,'ja')||a.no-b.no);
}
export function parseEntries(html       ,id       )        {
 for(const table of html.matchAll(/<table\b[^>]*class="racecard_table"[^>]*>([\s\S]*?)<\/table>/gi)){
  if(!/競走得点/.test(table[1]))continue;
  const hasTacticsHeader=[...table[1].matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)].some(row=>{
   const columns=[...row[1].matchAll(/<th\b[^>]*>([\s\S]*?)<\/th>/gi)].map(cell=>clean(cell[1]).replace(/\s/g,''));
   return columns.slice(0,11).join(',')==='競走得点,S,B,逃,捲,差,マ,1着,2着,3着,着外';
  });
  const entries        =[];
  for(const row of table[1].matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)){
   const cells=[...row[1].matchAll(/<td\b([^>]*)>([\s\S]*?)<\/td>/gi)];
   const num=cells.find(c=>/class="num(?:\s|")/.test(c[1]));const ix=cells.findIndex(c=>/class="rider(?:\s|")/.test(c[1]));if(!num||ix<0)continue;
   const rider=cells[ix][2];const profile=clean(rider.match(/<span[^>]*class="home"[^>]*>([\s\S]*?)<\/span>/)?.[1]||'');
   const parts=profile.split('/');const name=clean(rider.replace(/<span[^>]*class="home"[^>]*>[\s\S]*?<\/span>/,'' )).replace(/\s/g,'');
   const pref=(parts[0]||'').replace(/\s/g,'');const term=Number(parts[2]?.match(/^\d+/)?.[0]);const car=Number(clean(num[2]).match(/[1-9]/)?.[0]);
   if(!name||!pref||!term||!car)throw Error('選手情報の照合に必要な項目を取得できませんでした');
   const cls=clean(cells[ix+1]?.[2]||'');if(cls.startsWith('L'))throw Error('ガールズは集計対象外です');
   const rawScore=clean(cells[ix+4]?.[2]||'');
   const score=/^\d+\.\d{2}$/.test(rawScore)?Number(rawScore):undefined;
   let tactics                       ;
   if(hasTacticsHeader){
    const counts=cells.slice(ix+6,ix+15).map(cell=>clean(cell[2]));
    if(counts.length===9&&counts.every(value=>/^\d+$/.test(value))){
     const [back,escape,sprint,pass,follow,first,second,third,other]=counts.map(Number);
     const starts=first+second+third+other;
     if(starts>0&&back<=starts&&escape+sprint+pass+follow<=starts){
      tactics={starts,back,finishes:[escape,sprint,pass,follow]};
     }
    }
   }
   entries.push({car,name,...(tactics?{tactics}:{}),...(score===undefined?{}:{score}),key:`${name}|${pref}|${term}`,pref,term,class:cls,absent:/欠車|欠場/.test(profile+clean(row[1]))});
  }
  if(entries.length>=5&&entries.length<=9&&new Set(entries.map(e=>e.car)).size===entries.length)return entries;
 }
 throw Error('公開出走表を読み取れませんでした。公開前または取得先の形式変更の可能性があります。');
}

