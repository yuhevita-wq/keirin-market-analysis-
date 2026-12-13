from train import *
def check():
    rng=np.random.default_rng(26)
    rows=[]
    for d in ['2023-01-01',*DATES]:
        for n in [5,6,7,9]:
            for _ in range(8):
                x=rng.random((n,41))
                l=np.arange(n)//2
                p=np.ones((1,n,4))
                pays={}
                for m,X,k in candidates(p,l[None,:],x[:1,25:],n,{'line':0,'width':504}):
                    assert np.isclose(X[0,:,0].sum(),3 if m=='wide' else 1)
                    if 'waku' in m:assert '4-4' in k and '1-1' not in k
                    pays[m]={k[0,0]:500}
                rows.append((d,x,l,dict(finish_order=rng.permutation(n)+1,payout_yen=pays)))
    for test in [False,True]:
        result=trial(rows,dict(choose([]),threshold=0,iters=2),test)
        assert result['wide']['total']['races']==(32 if test else 96)
        assert result['2wakutan']['total']['races']==(8 if test else 24)
    assert stats(np.array([[500,300],[0,0]]),np.ones((2,2),bool))['roi']==200
if __name__=='__main__':check()
