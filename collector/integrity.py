"""Cross-check the source, odds and published payouts before scoring."""
import re, unicodedata
def same_race(title,venue,no):
    s=' '.join(unicodedata.normalize('NFKC',title).split())
    return bool(venue and s.startswith(unicodedata.normalize('NFKC',venue)+'競輪') and re.search(r'\s0*'+str(no)+r'R\s',s))
def verify_payouts(rows,paid):
    if not paid:return
    top=[]
    for pos in (1,2,3):
        cars=[x['car_no'] for x in rows if x['finish_position']==pos]
        if len(cars)!=1:raise ValueError('上位同着または着順未確認')
        top.append(cars[0])
    if len(set(top))!=3:raise ValueError('着順の車番重複')
    for t,n,sep in [('3連単',3,'-'),('3連複',3,'='),('2車単',2,'-'),('2車複',2,'=')]:
        picked=top[:n] if sep=='-' else sorted(top[:n])
        values=[(k,int(v)) for typ,k,v in paid if typ==t]
        if len(values)!=1 or values[0][0]!=sep.join(map(str,picked)) or values[0][1]<=0:
            raise ValueError('着順・払戻の照合不一致')
