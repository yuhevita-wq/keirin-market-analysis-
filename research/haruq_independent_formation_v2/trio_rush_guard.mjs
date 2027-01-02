// Keep exact RUSH six-ticket formation as control; CORE remains odds-independent.
// Alternative ticket sets may use any natural formation width. No outcomes enter selection.
import {candidates} from './trio_selector.mjs'
const sum=a=>a.reduce((s,v)=>s+v,0)
const EPS=1e-6
function desc(f,ix,q,o,u,base){
 const k=ix.length,coreP=sum(ix.map(i=>q[i])),co=1/sum(ix.map(i=>1/o[i]))
 return {family:f,ix:[...ix],coreP,co,minO:Math.min(...ix.map(i=>o[i])),coreFlat:sum(ix.map(i=>q[i]*o[i]))/k,rushFlat:sum(ix.map(i=>u[i]))/k,coreDutch:coreP*co,rushDutch:sum(ix.map(i=>u[i]/o[i]))*co,overlap:ix.filter(i=>base.has(i)).length,edits:k+base.size-2*ix.filter(i=>base.has(i)).length}
}
// Integer equal-payout simulation: maximize worst payout on a fixed 100-yen-unit budget.
export function integerAllocation(ix,o,B){
 if(B<ix.length)return null
 const counts=m=>ix.map(i=>Math.max(1,Math.ceil((m-EPS)/o[i])))
 let lo=0,hi=B*Math.max(...ix.map(i=>o[i]))
 for(let i=0;i<45;i++){const mid=(lo+hi)/2;if(sum(counts(mid))<=B)lo=mid;else hi=mid}
 const a=counts(lo)
 while(sum(a)<B){let j=0;for(let i=1;i<a.length;i++)if(a[i]*o[ix[i]]<a[j]*o[ix[j]])j=i;a[j]++}
 if(sum(a)!==B)throw Error('integer budget mismatch')
 return {stakes:a,minPayout:Math.min(...a.map((v,j)=>v*o[ix[j]]))}
}
export function guardRush(n,q,o,u,rush){
 if(rush.ix.length!==6||new Set(rush.ix).size!==6)throw Error('RUSH formation not exactly six')
 const original=new Set(rush.ix),b=desc(rush.family,rush.ix,q,o,u,original),out={}
 const put=(name,c,mode,stakes=null)=>{const coreEV=stakes?sum(c.ix.map((i,j)=>q[i]*o[i]*stakes[j]))/sum(stakes):mode==='flat'?c.coreFlat:c.coreDutch, rushEV=stakes?sum(c.ix.map((i,j)=>u[i]*stakes[j]))/sum(stakes):mode==='flat'?c.rushFlat:c.rushDutch;out[name]={...c,mode,stakes,coreEV,rushEV}}
 put('rush_original_flat',b,'flat')
 if(b.minO>6+EPS)put('original_flat_no_trigami',b,'flat')
 if(b.co>1+EPS)put('original_fractional_no_trigami',b,'dutch')
 if(b.coreFlat>=1.4&&b.minO>6+EPS)put('original_flat_ev14',b,'flat')
 if(b.coreDutch>=1.4&&b.co>1+EPS)put('original_fractional_ev14',b,'dutch')
 for(const B of [12,18,30]){
  const a=integerAllocation(b.ix,o,B)
  // Budget-matched controls use equal original tickets, not another sample.
  put('original_equal_'+B,b,'integer',Array(6).fill(B/6))
  if(a.minPayout>B+EPS)put('original_integer_no_trigami_'+B,b,'integer',a.stakes)
 }
 const best={}
 const offer=(name,c,mode,metric,nearest=true)=>{
  const score=metric==='core'?(mode==='flat'?c.coreFlat:c.coreDutch):metric==='rush'?(mode==='flat'?c.rushFlat:c.rushDutch):c.coreP
  const old=best[name]
  const distance=nearest?c.edits:0,oldDistance=old?(nearest?old.c.edits:0):Infinity
  if(!old||distance<oldDistance||(distance===oldDistance&&(score>old.score+EPS||(Math.abs(score-old.score)<=EPS&&c.coreP>old.c.coreP))))best[name]={c,mode,score}
 }
 for(const c0 of candidates(n)){
  // All widths are eligible; the RUSH control is the only fixed-six policy.
  const c=desc(c0.family,c0.ix,q,o,u,original)
  // Guard capture on the same independent CORE probabilities, not RUSH market scores.
  if(c.coreP+EPS<b.coreP)continue
  for(const mode of ['flat','dutch']){
   if(mode==='flat'?c.minO<=c.ix.length+EPS:c.co<=1+EPS)continue
   const ev=mode==='flat'?c.coreFlat:c.coreDutch
   for(const m of ['core','rush','capture']){
    offer('nearest_'+mode+'_'+m,c,mode,m)
    if(c.family===b.family)offer('same_family_'+mode+'_'+m,c,mode,m)
    if(c.edits<=2)offer('one_change_'+mode+'_'+m,c,mode,m)
    offer('flex_'+mode+'_'+m,c,mode,m,false)
    if(ev>=1.4)offer('flex_'+mode+'_'+m+'_ev14',c,mode,m,false)
    if(ev>=1.4)offer('nearest_'+mode+'_'+m+'_ev14',c,mode,m)
   }
  }
 }
 for(const [k,{c,mode}] of Object.entries(best)){
  put(k,c,mode)
  if(mode==='dutch')for(const B of [12,18,30]){
   const a=integerAllocation(c.ix,o,B)
   if(a&&a.minPayout>B+EPS)put(k+'_integer'+B,c,'integer',a.stakes)
  }
 }
 return out
}
if(process.argv[1]?.endsWith('trio_rush_guard.mjs')){
 const q=Array(35).fill(1/35),o=Array(35).fill(20),u=Array(35).fill(.8),ix=candidates(7).find(c=>c.ix.length===6).ix
 const v=guardRush(7,q,o,u,{family:'2軸',ix})
 if(!v.original_flat_no_trigami||!v.nearest_flat_core||v.nearest_flat_core.overlap!==6)throw Error('baseline preservation failure')
 for(const [k,c] of Object.entries(v)){if(c.ix.length<2)throw Error('invalid formation width');if(k.includes('integer')&&c.stakes&&sum(c.stakes)!==Number(k.match(/\d+$/)[0]))throw Error('budget invalid')}
 const wide=guardRush(7,q,o,u,{family:'2軸',ix})
 if(wide.flex_dutch_capture.ix.length<=6)throw Error('free width not exercised')
 if(integerAllocation([0,1,2,3,4,5],Array(6).fill(6),12).minPayout!==12)throw Error('break-even classification')
 console.log('RUSH baseline, flexible width, capture and integer stake invariants PASS')
}
