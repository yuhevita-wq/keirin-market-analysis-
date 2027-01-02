import {readFileSync} from 'node:fs'
import readline from 'node:readline'
import {trioFeatures,trioPredictWidthFeatures,pickWidth,TRIO_MODES,evalHead} from './public/trio-v2.mjs'
import {fastGuard} from './fast_guard.mjs'
import {TRIO_WIDTH_CONFIG} from './public/trio-width-spec.mjs'
const models=Object.fromEntries([['direct','direct-model'],['formation','formation-model'],['market','market-model'],['return','market-return-model']].map(([k,f])=>[k,JSON.parse(readFileSync(new URL('./public/data/trio-v2-'+f+'.json',import.meta.url)))]))
const fs=Math.fround, sum=a=>a.reduce((s,v)=>s+v,0)
function marketP(f,odds){const o=f.keys.map(k=>odds[k]),inv=o.map(v=>1/v),total=sum(inv),q=inv.map(v=>v/total),rank=Array(o.length);Array.from(o.keys()).sort((a,b)=>o[a]-o[b]||a-b).forEach((i,j)=>rank[i]=j+1);const x=f.x.map((r,i)=>[...r,Math.log(o[i]),Math.log(q[i]),rank[i]/o.length,1/Math.min(...o),total,sum(q.map(v=>v*v))].map(fs));const h=models.market,z=evalHead(h.model,x).map(v=>v/h.t),hi=Math.max(...z),e=z.map(v=>Math.exp(v-hi)),s=sum(e);return {p:q.map((v,i)=>v*(1-h.blend)+e[i]/s*h.blend),x,o}}
for await(const line of readline.createInterface({input:process.stdin})){
 try{
 const r=JSON.parse(line),f=trioFeatures(r.card,{race_type:r.phase,meeting_grade:r.grade},+r.id.slice(0,2));if(!f.line)throw Error('line unavailable')
 if(f.keys.join(',')!==r.keys.join(','))throw Error('keys mismatch')
 const M=marketP(f,r.odds);let out={marketP:M.p,rush:{}}
 for(const mode of ['formation']){const q=trioPredictWidthFeatures(f,r.odds,models,mode);out.rush[mode]={qualified:q.qualified,estimate:q.estimate,ix:q.tickets.map(t=>f.keys.indexOf(t.key)),family:q.family}}
 const direct=Object.fromEntries(Object.entries(models.direct.models).map(([k,h])=>[k,evalHead(h,f.x,'exp')]))
 const re=evalHead(models.return.model,M.x,'exp')
 const med=M.p.map((v,i)=>[v*M.o[i],re[i],(direct['0.95'][i]+direct['0.99'][i])/2].sort((a,b)=>a-b)[1])
 // Outcome label is not used by the selector; feasibility is diagnosed separately AFTER choices.
 out.guard=fastGuard(f.n,r.core,M.o,med,out.rush.formation)
 if(r.cross)out.crossGuard=fastGuard(f.n,r.cross,M.o,med,out.rush.formation)

 console.log(JSON.stringify(out))
 }catch(e){console.log(JSON.stringify({error:String(e.message)}))}
}
