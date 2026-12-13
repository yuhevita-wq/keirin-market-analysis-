import {daily,raceCardSource,allRaceResults} from '../lib/live.mjs'
import {publicOddsInput} from '../lib/input.mjs'
export default async function handler(req,res){
 res.setHeader('Cache-Control','no-store')
 try{
 const {day,id}=req.query
 if(typeof day!=='string'||!/^20\d\d-\d\d-\d\d$/.test(day))throw Error('日付を確認してください')
 const races=await daily(day)
 if(!id)return res.json({races})
 if(!races.some(r=>r.id===id))throw Error('指定日の対象外')
 const src=await raceCardSource(id)
 const result=await allRaceResults(id).catch(()=>null)
 const data={card:src.card,result}
 try{
 const {input,source}=await publicOddsInput(id,'auto',src)
 data.input=input;data.at=source.oddsAt
 }catch(e){data.reason=e.message}
 return res.json(data)
 }catch(e){return res.status(400).json({error:e.message})}
}

