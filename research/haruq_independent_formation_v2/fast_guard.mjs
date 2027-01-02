import { candidates } from './trio_selector.mjs'
import {guardRush} from './trio_rush_guard.mjs'
const EPS=1e-6
// Same candidate order, arithmetic order, constraints and tie-breaks as the deployed guard.
// Only requested policies are retained; no re-selection after calibration.
export function fastGuard(n,q,o,u,rush){
 if(rush.ix.length!==6||new Set(rush.ix).size!==6)throw Error('RUSH formation not exactly six')
 const b=rush.ix.reduce((s,i)=>s+q[i],0)
 const out={},best={}
 const offer=(name,c,s)=>{const old=best[name];if(!old||s>old.score+EPS||(Math.abs(s-old.score)<=EPS&&c.coreP>old.c.coreP))best[name]={c,score:s}}
 for(const c0 of candidates(n)){
  const ix=c0.ix;let coreP=0,inv=0,minO=Infinity,core=0,rush=0
  for(const i of ix)coreP+=q[i]
  if(coreP+EPS<b)continue
  for(const i of ix){inv+=1/o[i];minO=Math.min(minO,o[i]);core+=q[i]*o[i];rush+=u[i]/o[i]}
  const co=1/inv
  if(minO>ix.length+EPS)offer('flex_flat_core',{...c0,coreP,co,coreEV:core/ix.length,mode:'flat'},core/ix.length)
  if(co>1+EPS)offer('flex_dutch_rush',{...c0,coreP,co,coreEV:coreP*co,mode:'dutch'},rush*co)
 }
 for(const [k,v] of Object.entries(best))out[k]=v.c
 return out
}
if(process.argv[1]?.endsWith('fast_guard.mjs')){
 let seed=4321;const rand=()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/2**32
 for(const n of [5,6,7,8,9])for(let rep=0;rep<25;rep++){
  const m=n*(n-1)*(n-2)/6,a=Array.from({length:m},()=>rand()**2+.0001),s=a.reduce((x,y)=>x+y),q=a.map(v=>v/s),o=a.map(()=>Math.round((1+rand()**3*2000)*10)/10),u=a.map(()=>rand()*2),ix=[...Array(m).keys()].sort((i,j)=>q[j]-q[i]).slice(0,6),base={family:'2軸',ix}
  const f=fastGuard(n,q,o,u,base),g=guardRush(n,q,o,u,base)
  for(const k of ['flex_flat_core','flex_dutch_rush'])if(JSON.stringify(f[k]?.ix)!==JSON.stringify(g[k]?.ix)||Math.abs((f[k]?.coreEV??0)-(g[k]?.coreEV??0))>1e-12)throw Error('selector parity '+n+' '+k)
 }
 console.log('125 exact selector parity cases passed')
}
