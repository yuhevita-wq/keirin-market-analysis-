const $=id=>document.getElementById(id),esc=x=>String(x??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';'),num=x=>x.toLocaleString('ja'),yen=x=>num(x)+'円',pct=x=>x.toFixed(2)+'%',today=()=>new Date(Date.now()+32400000).toISOString().slice(0,10)
const names={wide:'一致ワイド','2wakutan':'2枠単','3rentan':'3連単','2shafuku':'2車複'},kind={wide:'wide','2wakutan':'frameExacta','3rentan':'trifecta','2shafuku':'quinella'}
const main='wide+2wakutan',full='wide+3rentan+2shafuku+2wakutan',title=k=>k===full?'4券種合算':k.split('+').map(m=>names[m]).join(' ＋ ')
const modes=[main,'wide','wide+3rentan',full,'3rentan','2shafuku','2wakutan']
$('mode').innerHTML=modes.map(m=>'<option value="'+m+'">'+(m===main?'キメラ　':'比較　')+title(m)+'</option>').join('')
let races=[],track='',id='',data={},epoch=0,task=0,historyData,showFinal=false
const current=()=>races.filter(r=>r.track===track),mode=()=>$('mode').value
const car=n=>'<span class="car" style="background:'+['','#fff','#1e282a','#d63c39','#2368c9','#ffda39','#168558','#ff8d1a','#e496c4','#81459e'][n]+';color:'+([1,5,7,8].includes(n)?'#172625':'white')+'">'+n+'</span>'
function tickets(d){
 return mode().split('+').flatMap(m=>(d.picks[m]||[]).map(t=>{
 const a=d.result?.markets[kind[m]],win=a?.payouts.find(w=>w.key===t.key)
 const refund=a&&(a.allRefund||t.key.split('-').some(n=>(m==='2wakutan'?a.refundFrames:a.refundCars)?.includes(+n)))
 let paid=refund?100:a?.status==='confirmed'?(a.specialYen??win?.yen??0):null
 return {...t,m,paid,hit:!!win&&!refund,refund}
 }))
}
function summarize(d){
 const ts=tickets(d),stake=ts.length*100,hit=ts.some(t=>t.hit),paid=ts.some(t=>t.paid==null)?null:ts.reduce((a,t)=>a+t.paid,0)
 return {ts,stake,paid,hit,label:!stake?'見送り':paid==null?ts.length+'点':hit?'的中':ts.every(t=>t.refund)?'返還':'不的中'}
}
function display(d){return d?.saved&&!showFinal?d.saved:d}
function nav(){
 $('tracks').innerHTML=[...new Set(races.map(r=>r.track))].map((t,i)=>'<button class="'+(track===t?'on':'')+'" data-i="'+i+'">'+esc(t.replace('競輪',''))+'</button>').join('')
 $('nums').innerHTML=current().map(r=>{
 const d=display(data[r.id]),s=d?.picks?summarize(d):null
 return '<button data-id="'+r.id+'" class="'+(id===r.id?'on ':'')+(s?.stake?'pick ':'')+(s?.hit?'hit':'')+'" '+(d?'data-tip="'+(s?.label??(d.busy?'計算中':'未計算'))+'"':'')+'>'+r.no+'R</button>'
 }).join('')
}
function ledger(){
 let html=''
 for(const live of [true,false]){
 const rows=[]
 for(const r of races){
 const d=data[r.id],a=live?(d?.saved||(!d?.final?d:null)):(d?.final?d:null)
 if(!a?.picks)continue
 const s=summarize(a)
 if(s.stake)rows.push({...s,r})
 }
 const done=rows.filter(s=>s.paid!=null),sum=k=>done.reduce((x,y)=>x+y[k],0),invest=sum('stake'),ret=sum('paid')
 html+='<h3>'+(live?'締切前に取得':'確定オッズで再計算')+'</h3><p>参加 '+rows.length+'R　確定 '+done.length+'R　的中 '+done.filter(s=>s.hit).length+'R</p>'+(invest?'<b>収支 '+yen(ret-invest)+'　回収率 '+pct(ret*100/invest)+'</b><br>投資 '+yen(invest)+'　払戻 '+yen(ret):'確定分なし')+rows.map(s=>'<div class="row"><button class="mini" data-jump="'+s.r.id+'" data-live="'+Number(live)+'">'+esc(s.r.track)+s.r.no+'R</button>'+s.label+'　'+(s.paid==null?'未確定':yen(s.paid-s.stake))+'</div>').join('')
 }
 $('ledger').innerHTML=html
}
function render(){
 nav();ledger()
 const r=races.find(x=>x.id===id);if(!r)return
 const raw=data[id],d=display(raw),c=raw?.card||d?.card
 let h='<section class="box"><div class="row"><h2>'+esc(r.track)+' '+r.no+'R</h2><span>'+esc(r.grade+'  '+r.type)+'</span></div>'
 if(raw?.saved&&raw.final)h+='<button class="mini" id="switch">'+(showFinal?'締切前の記録を見る':'確定オッズの再計算を見る')+'</button>'
 if(raw?.busy)h+='<p>取得中…</p>'
 if(raw?.reason)h+='<p class="notice">'+esc(raw.reason)+'</p>'
 if(d?.picks){
 const s=summarize(d),deadline=Date.parse(d.deadline)
 h+='<p><span class="tag '+(d.final?'gold':'')+'">'+(d.final?'確定後の再計算':deadline<=Date.now()?'締切前の記録':'締切前予想')+'</span>　締切 '+esc(d.deadline.slice(11,16))+'　<small>'+new Date(d.at).toLocaleTimeString('ja',{timeZone:'Asia/Tokyo'})+' 取得</small></p>'
 if(d.unsaved)h+='<p>端末に保存できませんでした</p>'
 if(mode()==='2wakutan'&&c.entries.length!==9)h+='<p>2枠単は対象外です。</p>'
 else if(!s.stake)h+='<h2>見送り</h2><p>選択中の方式で条件を満たす組番はありません。</p>'
 else{
 h+='<div class="bar row"><span><small>点数</small><strong>'+s.ts.length+'点</strong></span><span><small>各100円</small><strong>'+yen(s.stake)+'</strong></span><span><small>'+(s.paid==null?'結果':'収支')+'</small><strong>'+(s.paid==null?'未確定':yen(s.paid-s.stake))+'</strong></span></div>'
 for(const t of s.ts){
 h+='<div class="ticket"><div class="row"><span class="tag">'+names[t.m]+'</span><b>'+t.key.replaceAll('-',t.m==='wide'||t.m==='2shafuku'?'＝':'-')+'</b><span>'+[...new Set(t.odds)].join('〜')+'倍</span></div><div class="row"><small>'+t.prob.map((p,i)=>(t.m==='wide'?['Cross','Shin'][i]:'DRO')+' '+pct(p*100)).join(' ／ ')+'</small>'+(t.paid==null?'':'<b style="font-size:13px" class="'+(t.hit?'good':'bad')+'">'+(t.refund?'返還':t.hit?'的中 '+yen(t.paid):'不的中')+'</b>')+'</div></div>'
 }
 }
 if(!d.final)h+='<p class="muted">取得時点の予想です。締切・最新オッズは公式でご確認ください。</p>'
 }
 if(c){
 h+='<h3>並び予想</h3>'+(c.lines?.map(l=>'<span class="line">'+l.map(car).join('')+'</span>').join('')||'未取得')
 h+='<table><tr><th>車番・選手</th><th>地区</th><th>得点</th><th>B</th><th>逃 捲 差 マ</th></tr>'+c.entries.map(e=>'<tr><td>'+car(e.car)+' '+esc(e.name)+'</td><td>'+esc(e.pref)+'</td><td>'+(e.score?.toFixed(2)??'—')+'</td><td>'+(e.tactics?.back??'—')+'</td><td>'+(e.tactics?.finishes.join(' ')??'—')+'</td></tr>').join('')+'</table>'
 const finish=raw.result?.finishes?.filter(x=>x.rank&&x.rank<=3).sort((x,y)=>x.rank-y.rank)
 if(finish?.length)h+='<p>着順　'+finish.map(x=>x.rank+'着 '+car(x.car)).join(' ')+'</p>'
 }
 $('race').innerHTML=h+'<p><a rel="noopener" target="_blank" href="'+esc(r.url)+'">公式出走表・オッズ ↗</a></p></section>'
 if($('switch'))$('switch').onclick=()=>{showFinal=!showFinal;render()}
}
async function request(path,options){
 const res=await fetch(path,{...options,signal:AbortSignal.timeout(55000)})
 const obj=await res.json();if(!res.ok)throw Error(obj.error||'取得失敗');return obj
}
const key=x=>'chimera-v1-'+x
function saved(x){try{return JSON.parse(localStorage.getItem(key(x)))}catch{return null}}
async function calc(x){
 if(data[x]?.busy)return
 const e=epoch,day=$('day').value
 data[x]={...data[x],busy:true};render()
 let d={}
 try{
 const a=await request('/api/data?day='+day+'&id='+x)
 d={card:a.card,result:a.result,reason:a.reason,at:a.at}
 if(a.input){
 d.final=a.input.price_phase==='final';d.deadline=a.input.features.race.deadline
 d.picks=await request('/api/score',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(a.input)})
 if(!d.final)try{localStorage.setItem(key(x),JSON.stringify({...d,result:null}))}catch{d.unsaved=true}
 }
 }catch(err){d.reason='未計算　'+err.message}
 if(e!==epoch)return
 const old=saved(x)
 if(old&&(d.final||!d.picks))d.saved={...old,result:d.result}
 data[x]=d;render()
}
function select(x){id=x;showFinal=false;track=races.find(r=>r.id===x).track;render();if(!data[x]||(!data[x].busy&&!data[x].final))calc(x)}
async function loadDay(){
 const e=++epoch;task++;data={};races=[];id='';track='';nav();ledger();$('progress').innerHTML='';$('race').textContent='開催情報を取得中…'
 try{
 const a=await request('/api/data?day='+$('day').value);if(e!==epoch)return
 races=a.races;if(!races.length){$('race').textContent='対象の開催情報がありません。';return}
 for(const r of races){const old=saved(r.id);if(old)data[r.id]=old}
 select(races[0].id)
 }catch(err){if(e===epoch)$('race').textContent=err.message}
}
async function batch(list){
 if(!list.length)return
 const t=++task;let i=0,n=0
 function update(){if(task===t)$('progress').innerHTML='<progress max="'+list.length+'" value="'+n+'"></progress>'+n+' / '+list.length+'R　'+(n===list.length?'処理終了':'<button class="mini" id="stop">停止</button>')}
 update()
 async function worker(){while(t===task&&i<list.length){let x=list[i++].id;while(data[x]?.busy&&task===t)await new Promise(r=>setTimeout(r,200));if(task!==t)return;if(!data[x]?.final||!data[x].picks)await calc(x);n++;update()}}
 await Promise.all([worker(),worker()])
}
$('progress').onclick=e=>{if(e.target.id==='stop'){task++;$('progress').textContent='停止しました（処理中の分は反映）'}}
$('tracks').onclick=e=>{const i=e.target.dataset.i;if(i!=null)select(races.find(r=>r.track===[...new Set(races.map(y=>y.track))][i]).id)}
$('nums').onclick=e=>{if(e.target.dataset.id)select(e.target.dataset.id)}
$('ledger').onclick=e=>{const b=e.target.dataset;if(b.jump){select(b.jump);showFinal=b.live==='0';render();$('race').scrollIntoView()}}
$('batch').onclick=()=>batch(current());$('all').onclick=()=>batch(races);$('refresh').onclick=()=>id?calc(id):loadDay()
$('prev').onclick=()=>{$('day').stepDown();loadDay()};$('next').onclick=()=>{$('day').stepUp();loadDay()}
$('day').onchange=loadDay;$('today').onclick=()=>{$('day').value=today();loadDay()}
$('mode').onchange=()=>{render();record()}
$('today').click()


function record(){
 if(!historyData)return
 const v=historyData,k=mode(),a=v.primary[k]
 if(!a)return
 const row=(label,b)=>'<tr><td>'+label+'</td>'+(b?'<td class="'+(b.returned/b.tickets>=100?'good':'bad')+'">'+pct(b.returned/b.tickets)+'</td><td>'+pct(100*b.hit_races/b.races)+'</td><td>'+num(b.races)+'</td>':'<td colspan="3">対象なし</td>')+'</tr>'
 const head='<table><tr><th>区分</th><th>回収率</th><th>的中率</th><th>参加R</th></tr>'
 $('record').innerHTML='<h3>'+title(k)+'</h3><p>主評価　2025年1月〜2026年6月</p>'+head+row('合計',a)+['25年上期','25年下期','26年上期','参考 7〜9月','参考 10月'].map((x,i)=>row(x,v[i][k])).join('')+'</table><p>'+num(a.hit_races)+'R的中 ／ '+num(a.races)+'R参加　計'+num(a.tickets)+'点<br>投資 '+yen(a.tickets*100)+'　払戻 '+yen(a.returned)+'</p><p class="notice">確定オッズによる過去検証。比較して選んだ期間を含みます。2026年7〜10月に2枠単の対象はなく、10月は全体でも145Rです。</p><p>最高払戻の1レース分をゼロにした場合　'+pct((a.returned-a.max_payout)/a.tickets)+'</p><h3>主評価の全15通り</h3><div class="scroll">'+head+Object.entries(v.primary).sort(([,a],[,b])=>b.returned/b.tickets-a.returned/a.tickets).map(([m,b])=>row(title(m),b)).join('')+'</table></div><p class="muted">各100円均等。同じレースの複数的中は1Rとして数え、払戻は合算。全車券が2枠単の方式は9車のみです。</p>'
}
request('/replay.json').then(v=>{historyData=v;record()}).catch(()=>$('record').textContent='検証表の読み込み失敗')

