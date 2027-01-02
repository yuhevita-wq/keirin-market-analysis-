import {atlasSnapshotLoader} from './core-history-v11.mjs'
import {predictCoreV11} from './haruq-core-v11.mjs'
import {coreVersion} from './core-version.mjs'
import {load} from './inference.mjs'
import {historicCore,liveCore,predictCore} from './haruq-core.mjs'
import {featuresFromCard,evalHead,loadTrioModels} from './trio-v2.mjs'
import {compareSelectors} from './trio_selector.mjs'
const sum=a=>a.reduce((s,x)=>s+x,0)
export function aggregateTrio(trifecta,keys){
 const p=Object.fromEntries(keys.map(k=>[k,0]))
 for(const [k,v] of Object.entries(trifecta)){const a=k.split('-').map(Number),q=a.sort((a,b)=>a-b).join('-');if(a.length!==3||new Set(a).size!==3||!Object.hasOwn(p,q)||!Number.isFinite(v)||v<0)throw Error('CORE確率不整合');p[q]+=v}
 if(Math.abs(sum(Object.values(p))-1)>1e-5)throw Error('CORE確率合計不整合')
 return keys.map(k=>p[k])
}
export function rushEconomics(f,odds,models){
 const o=f.keys.map(k=>odds[k]);if(o.some(v=>!Number.isFinite(v)||v<1)||Object.keys(odds).length!==o.length)throw Error('全三連複オッズ未取得')
 const inv=o.map(v=>1/v),total=sum(inv),q=inv.map(v=>v/total),rank=Array(o.length)
 Array.from(o.keys()).sort((a,b)=>o[a]-o[b]||a-b).forEach((i,j)=>rank[i]=j+1)
 const x=f.x.map((r,i)=>[...r,Math.log(o[i]),Math.log(q[i]),rank[i]/o.length,1/Math.min(...o),total,sum(q.map(v=>v*v))].map(Math.fround))
 const h=models.market,z=evalHead(h.model,x).map(v=>v/h.t),hi=Math.max(...z),e=z.map(v=>Math.exp(v-hi)),s=sum(e)
 const direct=Object.fromEntries(Object.entries(models.direct.models).map(([k,h])=>[k,evalHead(h,f.x,'exp')]))
 const re=evalHead(models.return.model,x,'exp')
 return q.map((v,i)=>[(v*(1-h.blend)+e[i]/s*h.blend)*o[i],re[i],(direct['0.95'][i]+direct['0.99'][i])/2].sort((a,b)=>a-b)[1])
}
export async function coreTrio(c,date,input,odds,paid=[],loader=load,version=coreVersion()){
 if(!odds)return {status:'hold',reason:'三連複オッズ未取得'}
 if(paid.some(([t,k,y])=>t==='3連複'&&(!Number.isFinite(odds[k])||Math.abs(odds[k]*100-y)>.01)))return {status:'hold',reason:'三連複払戻照合不一致'}
 const d=date<='2026-10-31'?await historicCore(c.id,date,loader):await liveCore(c,date,input,version==='1.1'?atlasSnapshotLoader(date,loader):loader)
 if(!d)return {status:'hold',reason:'CORE保存特徴量なし'}
 const cars=Object.keys(c.riders).map(Number).sort((a,b)=>a-b)
 if(cars.join()!==d.cars.join()||d.cars.some((a,i)=>c.lines.find(l=>l.includes(a))?.indexOf(a)+1!==d.r[i][37]||c.lines.find(l=>l.includes(a))?.length!==d.r[i][38]||d.cars.some((b,j)=>i!==j&&(c.lines.some(l=>l.includes(a)&&l.includes(b))!==(d.p[i][j][10]>.5)))))return {status:'hold',reason:'出走表・並びとCORE不一致'}
 const f=featuresFromCard(c)
 if(!f.line||!Object.values(c.riders).every(r=>['age','win_rate','top2_rate','top3_rate','b_count','s_count','nige_count','makuri_count','sashi_count','mark_count'].every(k=>Number.isFinite(r[k]))))return {status:'hold',reason:'三連複の選手特徴量未確認'}
 const [model,rush]=await Promise.all([loader(version==='1.1'?'core-model-v11.json.gz':'core-model-v1.json.gz'),loadTrioModels()])
 if(version==='1.1'&&d.through)for(const a of d.raw)if(a[6]===-1)a[6]=NaN
 const projection=version==='1.1'?predictCoreV11(model,d):predictCore(model,d)
 const q=aggregateTrio(projection.trifecta,f.keys),o=f.keys.map(k=>odds[k]),u=rushEconomics(f,odds,rush)
 const {result}=compareSelectors(f.n,q,o,u)
 // Do not promote any comparison policy until the independent replay is reviewed.
 const candidates=Object.fromEntries(Object.entries(result).map(([k,v])=>[k,{...v,points:v.ix.length,tickets:v.ix.map(i=>({combination:f.keys[i],odds:o[i],core_probability:q[i]}))}]))
 return {status:'ready',version,candidates,selected:null,referenceOnly:true,production_purchase_enabled:false}
}
