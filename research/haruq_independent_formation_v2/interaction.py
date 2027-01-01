"""CORE v1.1 interaction design adapted to ATLAS OOF input.
Uses own/other heads/support, relative ability, role conflicts, and prior pair results.
No pretrained weights used for dates occurring before their training cutoff.
"""
import numpy as np
from collections import defaultdict
from itertools import combinations
def pair_history(ids,lines,labels,dates,cars):
 n=len(ids);out=np.full((n,9,9,6),np.nan,np.float32);state={}
 stride=int(np.max(ids))+1
 def k(a,b):return min(a,b)*stride+max(a,b)
 pending=[];last=None
 def apply():
  for key,sa,sb,both,a_win,same in pending:
   v=state.get(key)
   if v is None:v=[0,0,0,0,0,0];state[key]=v
   v[0]+=1;v[1]+=both;v[2]+=a_win;v[3]+=same;v[4]+=same*both;v[5]+=same*a_win
 for r in range(n):
  if dates[r]!=last:apply();pending=[];last=dates[r]
  num=int(np.count_nonzero(cars[r]));rank=labels[r]
  for i,j in combinations(range(num),2):
   a,b=int(ids[r,i]),int(ids[r,j])
   if a<=0 or b<=0 or a==b:continue
   key=k(a,b);v=state.get(key,[0,0,0,0,0,0]);ct,both,aw,sc,sb,saw=v
   # Use native missing for unobserved conditional frequency; retain counts.
   def vals(forward):
    return [np.log1p(ct),both/ct if ct else np.nan,(aw if forward else ct-aw)/ct if ct else np.nan,np.log1p(sc),sb/sc if sc else np.nan,(saw if forward else sc-saw)/sc if sc else np.nan]
   out[r,i,j]=vals(a<b);out[r,j,i]=vals(b<a)
   same=int(np.isfinite(lines[r,i]) and np.isfinite(lines[r,j]) and lines[r,i]==lines[r,j])
   # Require both actual ranks known; do not manufacture ordering.
   if not (np.isfinite(rank[i]) and np.isfinite(rank[j]) and rank[i]!=rank[j]):continue
   awin=int(rank[i]<rank[j]) if a<b else int(rank[j]<rank[i])
   pending.append((key,a,b,int(rank[i]<=3 and rank[j]<=3),awin,same))
 return out
def static(x,lines,pos,styles,cars,pair,sel):
 # Same conceptual feature families as CORE v1.1 static(): own head,
 # strongest opponent head, support, field-relative ability, pair evidence.
 n=len(x);out=[]
 for start in range(0,n,1000):
  sl=slice(start,start+1000);v=cars[sl]>0;ln=lines[sl];po=pos[sl];st=styles[sl];z=x[sl][:,:,sel];pa=pair[sl]
  known=np.isfinite(ln[:,:,None])&np.isfinite(ln[:,None,:])&v[:,:,None]&v[:,None,:]
  same=known&(ln[:,:,None]==ln[:,None,:]);eye=np.eye(9,dtype=bool)[None]
  own=same&~eye;opp=known&~same;head=(po==1)&v
  def avg(a,mask):
   ok=mask[:,:,:,None]&np.isfinite(a[:,None,:,:]);den=ok.sum(2)
   return np.divide(np.where(ok,a[:,None,:,:],0).sum(2),den,out=np.full((len(a),9,a.shape[-1]),np.nan,np.float32),where=den>0)
  def mx(a,mask):
   ok=mask[:,:,:,None]&np.isfinite(a[:,None,:,:]);return np.where(ok.any(2),np.where(ok,a[:,None,:,:],-1e9).max(2),np.nan)
  h=avg(z,same&head[:,None,:]);o=mx(z,opp&head[:,None,:]);support=avg(z,own);osupport=avg(z,opp)
  result=[x[sl],h,o,h-o,support,osupport,z-support,z-osupport]
  for mask in [own,opp&head[:,None,:],opp]:
   ok=mask[:,:,:,None]&np.isfinite(pa);den=ok.sum(2)
   result.append(np.divide(np.where(ok,pa,0).sum(2),den,out=np.full((len(z),9,pa.shape[-1]),np.nan,np.float32),where=den>0))
  same_style=(st[:,:,None]==st[:,None,:])&np.isfinite(st[:,:,None])&np.isfinite(st[:,None,:])
  extra=np.stack([own.sum(2),(opp&head[:,None,:]).sum(2),(own&(po[:,None,:]<po[:,:,None])).sum(2),(own&(po[:,None,:]>po[:,:,None])).sum(2),(opp&same_style).sum(2),(opp&head[:,None,:]&same_style).sum(2)],2).astype(np.float32)
  extra[~np.isfinite(ln)]=np.nan;result.append(extra)
  out.append(np.concatenate(result,axis=2).astype(np.float32))
 return np.concatenate(out)
