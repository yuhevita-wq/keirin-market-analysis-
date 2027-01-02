// Candidate generation for unordered trio: disjoint ticket sets, same structures as TRIO RUSH.
// Odds are used only for economics, never for the independent CORE probability.
const comb=(a,k)=>{const out=[];function rec(i,c){if(c.length===k){out.push(c);return}for(let j=i;j<=a.length-(k-c.length);j++)rec(j+1,[...c,a[j]])}rec(0,[]);return out}
const rg=n=>Array.from({length:n},(_,i)=>i),cache=new Map()
export function candidates(n){
 if(cache.has(n))return cache.get(n)
 const cars=rg(n),keys=comb(cars,3),lookup=new Map(keys.map((v,i)=>[v.join('-'),i])),key=v=>lookup.get([...v].sort((a,b)=>a-b).join('-')),seen=new Set(),out=[]
 function add(f,ix){ix=[...new Set(ix)].sort((a,b)=>a-b);if(ix.length<2)return;const id=ix.join(',');if(seen.has(id))return;seen.add(id);out.push({family:f,ix})}
 for(const a of comb(cars,2)){const other=cars.filter(x=>!a.includes(x));for(let k=2;k<=other.length;k++)for(const b of comb(other,k))add('2軸',b.map(i=>key([...a,i])))}
 for(const a of cars){const other=cars.filter(x=>x!==a);for(let k=3;k<=other.length;k++)for(const b of comb(other,k))add('1軸BOX',comb(b,2).map(v=>key([a,...v])))}
 for(let k=3;k<=n;k++)for(const b of comb(cars,k))add('全BOX',comb(b,3).map(key))
 for(const a of cars){const other=cars.filter(x=>x!==a);for(let k=2;k<=other.length-2;k++)for(const A of comb(other,k)){const rem=other.filter(x=>!A.includes(x));for(let l=k;l<=rem.length;l++)for(const B of comb(rem,l))add('1軸クロス',A.flatMap(b=>B.map(c=>key([a,b,c]))))}}
 cache.set(n,out);return out
}
const better=(a,b)=>!a||b.score>a.score+1e-12||(Math.abs(b.score-a.score)<=1e-12&&(b.ix.length<a.ix.length||(b.ix.length===a.ix.length&&b.coreP>a.coreP)))
// Common scoring formula for 6-point and variable widths. The RUSH median is
// an economic corroboration score, not a replacement for CORE probability.
export function compareSelectors(n,q,o,u,truth=-1){
 if(q.length!==o.length||u.length!==o.length||q.some(x=>!Number.isFinite(x)||x<0)||o.some(x=>!Number.isFinite(x)||x<1)||u.some(x=>!Number.isFinite(x)||x<0)||Math.abs(q.reduce((s,x)=>s+x,0)-1)>1e-5)throw Error('不正な確率・オッズ')
 const result={},available={},hitFeasible={}
 const defs=[
  ['rush6_unconstrained','flat',6,false,0,0,'rush'],
  ['rush6_no_trigami','flat',6,true,0,0,'rush'],
  ['rush_variable_no_trigami','flat',0,true,0,0,'rush'],
  ['consensus6_no_trigami','flat',6,true,0,0,'consensus'],
  ['consensus_variable_no_trigami','flat',0,true,0,0,'consensus'],
  ['core6_ev14','flat',6,true,1.4,0,'core'],
  ['core_variable_ev14','flat',0,true,1.4,0,'core'],
  ['core_probability_ev14','flat',0,true,1.4,0,'prob'],
  ['core_absolute_net_ev14','flat',0,true,1.4,0,'net'],
  ['core_dutch_probability_ev14','dutch',0,true,1.4,0,'prob'],
  ['core_dutch_absolute_net_ev14','dutch',0,true,1.4,0,'net'],
  ['agreement6_ev14','flat',6,true,1.4,1,'consensus'],
  ['agreement_variable_ev14','flat',0,true,1.4,1,'consensus'],
  ['agreement_variable_dutch_ev14','dutch',0,true,1.4,1,'consensus'],
  ['agreement6_dutch_ev14','dutch',6,true,1.4,1,'consensus'],
  ['rush_variable_dutch_no_trigami','dutch',0,true,0,0,'rush'],
 ]
 for(const c of candidates(n)){
  const k=c.ix.length;let coreP=0,coInv=0,evCore=0,evRush=0,weightedRush=0,minO=Infinity
  for(const i of c.ix){coreP+=q[i];coInv+=1/o[i];evCore+=q[i]*o[i];evRush+=u[i];weightedRush+=u[i]/o[i];minO=Math.min(minO,o[i])}
  const co=1/coInv,flatCore=evCore/k,flatRush=evRush/k
  // Exact payout constraint for equal 100-yen tickets; dutch is fractional reference.
  // Separate width comparisons; all natural formation widths are eligible.
  const widthDefs=[
   ['core_width_'+k+'_ev14','flat',k,true,1.4,0,'core'],
   ['core_width_'+k+'_prob_ev14','flat',k,true,1.4,0,'prob'],
   ['core_width_'+k+'_net_ev14','flat',k,true,1.4,0,'net'],
  ]
  for(const [name,mode,width,gate,ce,re,objective] of [...defs,...widthDefs]){
   if(width&&width!==k)continue
   let core=mode==='flat'?flatCore:coreP*co,rush=mode==='flat'?flatRush:weightedRush*co
   if(gate&&(mode==='flat'?minO<=k:co<=1))continue
   if(core+1e-12<ce||rush+1e-12<re)continue
   const score=objective==='core'?core:objective==='rush'?rush:objective==='prob'?coreP:objective==='net'?(core-1)*k:Math.min(core,rush)
   const val={...c,coreP,coreEV:core,rushEV:rush,score,co,minO,mode}
   if(better(result[name],val))result[name]=val
   available[name]=(available[name]||0)+1
   if(truth>=0&&c.ix.includes(truth))hitFeasible[name]=true
  }
 }
 return {result,available,hitFeasible}
}
// Small deterministic tests: no selection may produce a losing hit, and variable width is not capped at six.
export function selfTest(){
 const n=5,N=10,q=Array(N).fill(.1),o=Array(N).fill(20),u=Array(N).fill(2)
 const z=compareSelectors(n,q,o,u,0)
 if(!z.result.agreement_variable_ev14||z.result.agreement_variable_ev14.coreEV<1.4||z.result.agreement_variable_ev14.minO<=z.result.agreement_variable_ev14.ix.length)throw Error('profit gate failure')
 const v=compareSelectors(n,q,Array(N).fill(1.5),u,0)
 if(v.result.agreement_variable_ev14||v.result.rush_variable_no_trigami)throw Error('trigami gate failure')
 // Seven riders: every exact structure up to 35 tickets represented, no artificial ceiling.
 if(!candidates(7).some(x=>x.ix.length===35))throw Error('fixed-width ceiling')
 const alt=compareSelectors(7,Array(35).fill(1/35),Array(35).fill(70),Array(35).fill(2),0)
 if(alt.result.core_variable_ev14.ix.length!==2||alt.result.core_probability_ev14.ix.length!==35||alt.result.core_absolute_net_ev14.ix.length!==35)throw Error('width objective separation')
 if(JSON.stringify(alt.result)!==JSON.stringify(compareSelectors(7,Array(35).fill(1/35),Array(35).fill(70),Array(35).fill(2),34).result))throw Error('outcome leakage')
 console.log('Trio selector invariants passed; variable width objectives separated')
}
if(typeof process!=='undefined'&&process.argv[1]?.endsWith('trio_selector.mjs'))selfTest()
