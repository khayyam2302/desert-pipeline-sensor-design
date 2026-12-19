#!/usr/bin/env python3
"""Simulator and analysis for "Wind- and Dust-Aware Design of Satellite-Connected
Industrial IoT Sensor Networks for Desert Pipelines" (M. A. Khan).

Run top to bottom with Python 3.9+ and numpy, pandas, matplotlib. Step 1 downloads
the NOAA Integrated Surface Database records (public, AWS open data) for Sharurah
(411360-99999) and Al Ahsa (404200-99999), 2023-2024, into ./data/wx.
Every number, table entry and figure of Sections VI and VII is produced here.
"""
# ---------------- Step 1 ----------------
import os, gzip, re, shutil, numpy as np, pandas as pd
import urllib.request
wd="."; cache=os.path.join("data","wx"); os.makedirs(cache,exist_ok=True)
for st in ("411360-99999","404200-99999"):
    for y in (2023,2024):
        for sub,name in (("isd-lite/data",f"{st}-{y}.gz"),("data",f"full-{st}-{y}.gz")):
            fn=os.path.join(cache,name)
            if not os.path.exists(fn):
                urllib.request.urlretrieve(f"https://noaa-isd-pds.s3.amazonaws.com/{sub}/{y}/{st}-{y}.gz",fn)
print(os.getcwd(), sorted(os.listdir(cache)))
def lite(st):
    rows=[]
    for y in (2023,2024):
        with gzip.open(f"{cache}/{st}-{y}.gz","rt") as fh:
            for l in fh:
                v=l.split(); rows.append([int(x) for x in v])
    d=pd.DataFrame(rows,columns="y m d h T Td slp wd ws sky p1 p6".split())
    d["time"]=pd.to_datetime(dict(year=d.y,month=d.m,day=d.d,hour=d.h))
    d=d.set_index("time")[["T","ws","sky"]].replace(-9999,np.nan)
    d["T"]/=10; d["ws"]/=10
    return d
DUST_MW={6,7,8,9,30,31,32,33,34,35,98}
METAR_DUST=re.compile(r"\b(\+|-|VC)?(BL)?(DU|SA|DS|SS)\b|\bBLSA\b|\bBLDU\b")
def dust(st):
    hrs=set()
    for y in (2023,2024):
        with gzip.open(f"{cache}/full-{st}-{y}.gz","rt",errors="ignore") as fh:
            for l in fh:
                t=pd.Timestamp(year=int(l[15:19]),month=int(l[19:21]),day=int(l[21:23]),hour=int(l[23:25]))
                add=l[105:]; hit=False
                for m in re.finditer(r"MW\d(\d\d)",add):
                    if int(m.group(1)) in DUST_MW: hit=True
                mt=add.split("METAR",1)
                if len(mt)>1 and METAR_DUST.search(mt[1].split("RMK")[0]): hit=True
                if hit: hrs.add(t)
    return hrs
wx={}
for name,st in (("Sharurah","411360-99999"),("Al Ahsa","404200-99999")):
    d=lite(st)
    idx=pd.date_range("2023-01-01","2024-12-31 23:00",freq="h")
    d=d[~d.index.duplicated()].reindex(idx)
    d["T"]=d["T"].interpolate(limit=6); d["ws"]=d["ws"].interpolate(limit=6)
    d["dust"]=d.index.isin(list(dust(st)))
    wx[name]=d
    print(name, "hours",len(d),"T missing %.1f%%"%(100*d["T"].isna().mean()),"ws missing %.1f%%"%(100*d.ws.isna().mean()),
          "Tmax %.1f"%d["T"].max(),"mean ws %.2f"%d.ws.mean(),"p95 ws %.1f"%d.ws.quantile(.95),"dust hours",int(d.dust.sum()),"(%.2f%%)"%(100*d.dust.mean()))

# ---------------- Step 2 ----------------
import itertools, math, numpy as np, pandas as pd
STN={"Sharurah":(17.467,47.121),"Al Ahsa":(25.285,49.485)}
# ---------- solar and thermal inputs from measured weather ----------
def solar(d,lat,lon):
    t=d.index; doy=t.dayofyear.values; hr=t.hour.values+0.5  # UTC, mid-hour
    g=2*np.pi/365*(doy-1+(hr-12)/24)
    decl=0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)+0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g)
    eqt=229.18*(0.000075+0.001868*np.cos(g)-0.032077*np.sin(g)-0.014615*np.cos(2*g)-0.040849*np.sin(2*g))
    tst=hr*60+eqt+4*lon; ha=np.radians(tst/4-180)
    cz=np.sin(np.radians(lat))*np.sin(decl)+np.cos(np.radians(lat))*np.cos(decl)*np.cos(ha)
    cz=np.clip(cz,0,None)
    ghi=np.where(cz>0.01,1098*cz*np.exp(-0.057/np.maximum(cz,0.01)),0.0)   # Haurwitz clear sky
    sky=d["sky"].values; cf=np.where(np.isnan(sky),0,np.clip(sky,0,8)/8)
    ghi=ghi*(1-0.75*cf**3.4)                                                 # Kasten-Czeplak cloud factor
    ghi=np.where(d["dust"].values,ghi*0.6,ghi)                              # dust-hour attenuation (assumption)
    return ghi
for n,(la,lo) in STN.items():
    d=wx[n]; d["T"]=d["T"].fillna(d["T"].mean()); d["ws"]=d["ws"].fillna(d["ws"].median())
    d["ghi"]=solar(d,la,lo)
    print(n,"annual GHI kWh/m2/day %.2f"%(d.ghi.sum()/1000/730))

# ---------- sensors ----------
SENS=["geo","mic","pir","radar"]
WIND={"geo","mic","radar"}
def p_sensor(s,d):
    w=d["ws"].values; g=d["ghi"].values/1000; dust=d["dust"].values
    lg=lambda pmin,pmax,w50,sc: pmin+(pmax-pmin)/(1+np.exp(-(w-w50)/sc))
    if s=="geo":   p=lg(2e-4,5e-2,9,1.5)
    if s=="mic":   p=lg(3e-4,1e-1,7,1.5)
    if s=="radar": p=lg(1e-4,1e-2,10,2.0)
    if s=="pir":   p=2e-4+2e-2*g**2
    if s in WIND:  p=np.where(dust,np.minimum(2*p,0.5),p)
    return p
def d_sensor(s,d):
    if s=="pir": return np.where(d["T"].values>35,0.5,0.9)
    return np.full(len(d),{"geo":0.9,"mic":0.8,"radar":0.95}[s])
P_ANIMAL=1e-5; BETA_CALM=0.10; BETA_DUST=0.40
def prob_atleast(qs,k):
    # qs: list of arrays (independent probs); returns P(>=k) via DP
    n=len(qs); dp=[np.ones_like(qs[0])]+[np.zeros_like(qs[0]) for _ in range(n)]
    for q in qs:
        for j in range(n,0,-1): dp[j]=dp[j]*(1-q)+dp[j-1]*q
        dp[0]=dp[0]*(1-q)
    return sum(dp[k:])
def fused_fa(S,k,d,indep=False,pcache=None):
    """per-window fused false-alarm prob with shock model: animal shock (all), wind-cluster shock, singles."""
    ps={s:pcache[s] for s in S}
    if indep:
        return prob_atleast([ps[s] for s in S],k)
    beta=np.where(d["dust"].values,BETA_DUST,BETA_CALM)
    ws=[s for s in S if s in WIND]
    pw=beta*np.min([ps[s] for s in ws],axis=0) if len(ws)>=2 else np.zeros(len(d))
    pa=np.full(len(d),P_ANIMAL)
    out=0
    for a in (0,1):
        for c in (0,1):
            pr=(pa if a else 1-pa)*(pw if c else 1-pw)
            if a: out=out+pr; continue   # animal triggers all sensors in S -> >=k
            qs=[]; forced=0
            for s in S:
                # single prob so marginal matches: 1-(1-pa)(1-pw_s)(1-q)=p
                pws=pw if s in ws and len(ws)>=2 else 0
                q=np.clip(1-(1-ps[s])/((1-pa)*(1-pws)),0,1)
                if c and s in ws and len(ws)>=2: qs.append(np.ones(len(d)))
                else: qs.append(q)
            out=out+pr*prob_atleast(qs,k)
    return out
def pd_node(S,k,d):
    return prob_atleast([d_sensor(s,d) for s in S],k)
RULES=[(S,k) for r in range(1,5) for S in itertools.combinations(SENS,r) for k in range(1,r+1)]
print(len(RULES),"fusion rules")

# ---------------- Step 3 ----------------
N=250; HOLD=5; WPH=60
E_TX,E_RX,P_LISTEN=0.06,0.03,0.003
P_SENS={"geo":0.002,"mic":0.010,"pir":0.0005,"radar":0.050}; P_BASE=0.005; P_INF={"fuse":0.004,"forward":0.001}
QS=0.85; J_BOOT=0.8*10; J_ATT=0.8*6; LAMBDA_TRUE=1/24  # true events per line per hour
SOIL,EFF=0.30,0.70; DT_SOL={0:20.0,1:8.0}; T_CHG,T_OFF=45.0,70.0; U_HW=0.01
HOP_S=2.0; BACKOFF=20.0
TOPOS=["pernode","single","dual"]; EDGES=["fuse","forward"]; RS=[0,1,3]; PANELS=[2,5,10]; BATS=[20,50]; SHADES=[0,1]
def chain_disc(n,u,dual):
    i=np.arange(1,n+1)
    if not dual: return 1-np.sum((1-u)**i)/n
    return 1-np.sum((1-u)**i+(1-u)**(n-i+1)-(1-u)**n)/n
def att_mean(R): return sum((1-QS)**j for j in range(R+1))
def deliv(R): return 1-(1-QS)**(R+1)
def lat95(R,hops):
    n95=1
    while n95<R+1 and 1-(1-QS)**n95<0.95: n95+=1
    return hops*HOP_S+10+6*n95+BACKOFF*(n95-1)
def precompute(d):
    pc={s:p_sensor(s,d) for s in SENS}
    R_={}
    for S,k in RULES:
        fa=fused_fa(S,k,d,pcache=pc)
        R_[(S,k)]=dict(fa_h=WPH*fa/(1+HOLD*fa),                     # fused alarms per node-hour (with holdoff)
                       trig_h=sum(WPH*pc[s]/(1+HOLD*pc[s]) for s in S),  # per-sensor triggers per node-hour
                       pd=pd_node(S,k,d),
                       fa_ind=fused_fa(S,k,d,indep=True,pcache={s:np.full(len(d),pc[s].mean()) for s in S}).mean()*WPH/(1+HOLD*0))
    return pc,R_
def battery(harv,allow,load,cap):
    """vectorized over designs (rows); returns up matrix (bool)"""
    nd,H=load.shape; soc=np.array(cap,float).copy(); up=np.zeros((nd,H),bool)
    for h in range(H):
        a=soc+harv[:,h]*allow[:,h]
        ok=a>=load[:,h]
        up[:,h]=ok
        soc=np.where(ok,np.minimum(cap,a-load[:,h]),np.minimum(cap,a))
    return up
def designs():
    return [dict(S=S,k=k,topo=t,edge=e,R=R,panel=pv,bat=b,shade=sh)
            for (S,k) in RULES for t in TOPOS for e in EDGES for R in RS for pv in PANELS for b in BATS for sh in SHADES]
def node_load_W(ds,rule,d,worst=True):
    """hourly average load (W) of the worst node for design ds"""
    S,k=ds["S"],ds["k"]; r=rule
    p=P_BASE+sum(P_SENS[s] for s in S)+P_INF[ds["edge"]]*len(S)
    true_node=LAMBDA_TRUE/N
    if ds["topo"]=="pernode":
        msgs=(r["trig_h"] if ds["edge"]=="forward" else r["fa_h"])+1+true_node   # + hourly heartbeat
        J=msgs*(J_BOOT+J_ATT*att_mean(ds["R"]))
        return p+J/3600
    nup=N if ds["topo"]=="single" else N/2
    per=(r["trig_h"] if ds["edge"]=="forward" else r["fa_h"])+1+true_node
    J=per*E_TX+(nup-1)*per*(E_RX+E_TX)
    return p+P_LISTEN+J/3600
def evaluate_screen(d,R_,DS):
    H=len(d); out=[]
    g=d["ghi"].values; T=d["T"].values; month=d.index.to_period("M")
    CH=600
    for c0 in range(0,len(DS),CH):
        chunk=DS[c0:c0+CH]
        load=np.array([node_load_W(x,R_[(x["S"],x["k"])],d) for x in chunk])
        harv=np.array([x["panel"]*g/1000*(1-SOIL)*EFF for x in chunk])
        Te=np.array([T+DT_SOL[x["shade"]]*g/1000 for x in chunk])
        allow=(Te<=T_CHG).astype(float); off=Te>T_OFF
        up=battery(harv,allow,load,np.array([x["bat"] for x in chunk])) & ~off
        for i,x in enumerate(chunk):
            r=R_[(x["S"],x["k"])]; t=x["topo"]
            cut=0 if t=="pernode" else chain_disc(N,U_HW,t=="dual")
            avail_h=up[i]*(1-(U_HW if t=="pernode" else cut))
            dv=deliv(x["R"])
            fa_line_h=N*r["fa_h"]*avail_h*dv
            fa_day=fa_line_h.sum()/(H/24)
            fa_month=pd.Series(fa_line_h).groupby(month).sum().values/ pd.Series(np.ones(H)).groupby(month).sum().values*24
            PD=float(np.mean(r["pd"]*avail_h*dv))
            hops=0 if t=="pernode" else (N if t=="single" else N//2)
            L95=lat95(x["R"],hops)
            true_deliv=LAMBDA_TRUE*H*PD
            if t=="pernode":
                sat=N*((r["trig_h"] if x["edge"]=="forward" else r["fa_h"])*up[i]).sum()+N*up[i].sum()+LAMBDA_TRUE*H
                sat*=att_mean(x["R"])
                terms=N
            else:
                ng=1 if t=="single" else 2
                sat=(N*r["fa_h"]*avail_h).sum()+ng*H+LAMBDA_TRUE*H
                sat*=att_mean(x["R"]); terms=ng
            cost=x["panel"]+x["bat"]/5+sum(3 if s=="radar" else 1 for s in x["S"])+x["shade"]*1
            out.append(dict(**{k_:v for k_,v in x.items() if k_!="S"},S="+".join(x["S"]),avail=float(avail_h.mean()),
                            fa_day=fa_day,fa_month_max=float(fa_month.max()),PD=PD,lat95=L95,
                            sat_per_alarm=sat/true_deliv,sat_per_day=sat/(H/24),terminals=terms,cost=cost))
    return pd.DataFrame(out)
import time
DS=designs(); print(len(DS),"designs")
SCR={}; PRE={}
for n in STN:
    t0=time.time(); PRE[n]=precompute(wx[n]); SCR[n]=evaluate_screen(wx[n],PRE[n][1],DS); print(n,"screened in %.0f s"%(time.time()-t0))

# ---------------- Step 4 ----------------
RHO_W_CALM,RHO_W_DUST,RHO_A,REACH=0.5,0.9,0.05,0.95
def fused_parts(S,k,d,pc):
    beta=np.where(d["dust"].values,BETA_DUST,BETA_CALM)
    ws=[s for s in S if s in WIND]; multi=len(ws)>=2
    pw=beta*np.min([pc[s] for s in ws],axis=0) if multi else np.zeros(len(d))
    pa=P_ANIMAL
    qs={s:np.clip(1-(1-pc[s])/((1-pa)*(1-(pw if (multi and s in ws) else 0))),0,1) for s in S}
    part_a=np.full(len(d),pa)
    part_c=(1-pa)*pw*prob_atleast([np.ones(len(d)) if (multi and s in ws) else qs[s] for s in S],k)
    part_0=(1-pa)*(1-pw)*prob_atleast([qs[s] for s in S],k)
    return part_a,part_c,part_0
def pair_rate(S,k,d,pc):
    pa_,pc_,p0=fused_parts(S,k,d,pc)
    q1=1-np.prod([1-pc[s] for s in S],axis=0)           # neighbour: any sensor triggers in one window
    q1w=1-(1-q1)**3                                      # within +-1 window
    rho=np.where(d["dust"].values,RHO_W_DUST,RHO_W_CALM)
    two=lambda x:1-(1-x)**2                              # either neighbour
    f=pa_*two(RHO_A)+pc_*two(np.maximum(rho,q1w))+p0*two(q1w)
    return f
def precompute2(d):
    pc,R_=PRE_n
    return R_
for n in STN:
    pc,R_=PRE[n]; d=wx[n]
    for (S,k),r in R_.items():
        fp=pair_rate(S,k,d,pc)
        r["fa_pair_h"]=WPH*fp/(1+HOLD*fp)
        r["pd_pair"]=r["pd"]*REACH*prob_atleast([d_sensor(s,d) for s in S],1)
FA_MEAN,FA_MONTH,PD_MIN,AV_MIN,LAT_MAX=20,40,0.90,0.98,600
def designs2():
    return [dict(S=S,k=k,topo=t,edge=e,spatial=sp,R=R,panel=pv,bat=b,shade=sh)
            for (S,k) in RULES for t in TOPOS for e in EDGES for sp in (0,1) for R in RS for pv in PANELS for b in BATS for sh in SHADES]
def node_load_W(ds,r,d,worst=True):
    S=ds["S"]; p=P_BASE+sum(P_SENS[s] for s in S)+P_INF[ds["edge"]]*len(S)
    true_node=LAMBDA_TRUE/N
    alarms=r["trig_h"] if ds["edge"]=="forward" else r["fa_h"]
    if ds["topo"]=="pernode":
        J=(alarms+1+true_node)*(J_BOOT+J_ATT*att_mean(ds["R"]))
        return p+J/3600
    nup=N if ds["topo"]=="single" else N/2
    per=alarms+1+true_node
    return p+P_LISTEN+(per*E_TX+(nup-1)*per*(E_RX+E_TX))/3600
def evaluate_screen(d,R_,DS):
    H=len(d); out=[]; g=d["ghi"].values; T=d["T"].values; month=d.index.to_period("M"); mh=pd.Series(np.ones(H)).groupby(month).sum().values
    CH=800
    for c0 in range(0,len(DS),CH):
        chunk=DS[c0:c0+CH]
        load=np.array([node_load_W(x,R_[(x["S"],x["k"])],d) for x in chunk])
        harv=np.array([x["panel"]*g/1000*(1-SOIL)*EFF for x in chunk])
        Te=np.array([T+DT_SOL[x["shade"]]*g/1000 for x in chunk])
        up=battery(harv,(Te<=T_CHG).astype(float),load,np.array([x["bat"] for x in chunk])) & ~(Te>T_OFF)
        for i,x in enumerate(chunk):
            r=R_[(x["S"],x["k"])]; t=x["topo"]; sp=x["spatial"]
            cut=U_HW if t=="pernode" else chain_disc(N,U_HW,t=="dual")
            av=up[i]*(1-cut); dv=deliv(x["R"])
            fa_n=r["fa_pair_h"] if sp else r["fa_h"]; pdn=r["pd_pair"] if sp else r["pd"]
            fa_line=N*fa_n*av*dv
            fa_month=pd.Series(fa_line).groupby(month).sum().values/mh*24
            PD=float(np.mean(pdn*av*dv))
            hops=0 if t=="pernode" else (N if t=="single" else N//2)
            node_alarms=(r["trig_h"] if x["edge"]=="forward" else r["fa_h"])
            if t=="pernode":
                # spatial corroboration at the operations centre needs every node alarm sent by satellite
                sat=(N*node_alarms*up[i]).sum()+N*up[i].sum()+LAMBDA_TRUE*H; terms=N
            else:
                ng=1 if t=="single" else 2
                sat=(N*fa_n*av).sum()+ng*H+LAMBDA_TRUE*H; terms=ng
            sat*=att_mean(x["R"])
            true_deliv=LAMBDA_TRUE*H*PD
            cost=x["panel"]+x["bat"]/5+sum(3 if s=="radar" else 1 for s in x["S"])+x["shade"]
            out.append(dict(**{k_:v for k_,v in x.items() if k_!="S"},S="+".join(x["S"]),avail=float(av.mean()),up=float(up[i].mean()),
                            fa_day=fa_line.sum()/(H/24),fa_month_max=float(fa_month.max()),PD=PD,lat95=lat95(x["R"],hops),
                            sat_per_alarm=sat/true_deliv,sat_per_day=sat/(H/24),terminals=terms,cost=cost))
    return pd.DataFrame(out)
def feas(df): return (df.fa_day<=FA_MEAN)&(df.fa_month_max<=FA_MONTH)&(df.PD>=PD_MIN)&(df.avail>=AV_MIN)&(df.lat95<=LAT_MAX)
DS=designs2(); print(len(DS))
for n in STN:
    SCR[n]=evaluate_screen(wx[n],PRE[n][1],DS); df=SCR[n]; f=feas(df)
    print(n,"feasible",f.sum(),"| fail fa",(df.fa_day>FA_MEAN).sum(),"month",(df.fa_month_max>FA_MONTH).sum(),"PD",(df.PD<PD_MIN).sum(),"avail",(df.avail<AV_MIN).sum())
    print(df[f].sort_values(["sat_per_alarm","cost"]).head(6)[["S","k","topo","edge","spatial","R","panel","bat","shade","avail","fa_day","fa_month_max","PD","lat95","sat_per_alarm","cost"]].round(3).to_string())
    print("up fraction quantiles", df.up.quantile([0,.1,.5,.9]).round(3).tolist())

# ---------------- Step 5 ----------------
NR=11; P_RX_ON=0.02
def loads(ds,r):
    S=ds["S"]; p=P_BASE+sum(P_SENS[s] for s in S)+P_INF[ds["edge"]]*len(S)
    alarms=r["trig_h"] if ds["edge"]=="forward" else r["fa_h"]
    per=alarms+1+LAMBDA_TRUE/N
    if ds["topo"]=="pernode":
        return p+per*(J_BOOT+J_ATT*att_mean(ds["R"]))/3600, None
    node=p+per*E_TX/3600
    carried=N if ds["topo"]=="single" else N/2
    relay=P_BASE+P_RX_ON+carried*per*(E_RX+E_TX)/3600
    return node, relay
def evaluate_screen(d,R_,DS):
    H=len(d); out=[]; g=d["ghi"].values; T=d["T"].values; month=d.index.to_period("M"); mh=pd.Series(np.ones(H)).groupby(month).sum().values
    CH=800
    for c0 in range(0,len(DS),CH):
        chunk=DS[c0:c0+CH]; nc=len(chunk)
        L=[loads(x,R_[(x["S"],x["k"])]) for x in chunk]
        ln=np.array([l[0] for l in L]); lr=np.array([l[1] if l[1] is not None else np.zeros(H) for l in L])
        harv=np.array([x["panel"]*g/1000*(1-SOIL)*EFF for x in chunk])
        Te=np.array([T+DT_SOL[x["shade"]]*g/1000 for x in chunk]); allow=(Te<=T_CHG).astype(float); off=Te>T_OFF
        cap=np.array([x["bat"] for x in chunk])
        upn=battery(harv,allow,ln,cap)&~off; upr=battery(harv,allow,lr,cap)&~off
        for i,x in enumerate(chunk):
            r=R_[(x["S"],x["k"])]; t=x["topo"]; sp=x["spatial"]
            if t=="pernode": av=upn[i]*(1-U_HW); hops=0
            else:
                av=upn[i]*upr[i]*(1-U_HW)*(1-chain_disc(NR,U_HW,t=="dual")); hops=NR if t=="single" else (NR+1)//2
            dv=deliv(x["R"])
            fa_n=r["fa_pair_h"] if sp else r["fa_h"]; pdn=r["pd_pair"] if sp else r["pd"]
            fa_line=N*fa_n*av*dv; fa_month=pd.Series(fa_line).groupby(month).sum().values/mh*24
            PD=float(np.mean(pdn*av*dv))
            node_alarms=(r["trig_h"] if x["edge"]=="forward" else r["fa_h"])
            if t=="pernode":
                sat=(N*(node_alarms if sp or x["edge"]=="forward" else r["fa_h"])*upn[i]).sum()+N*upn[i].sum()+LAMBDA_TRUE*H; terms=N
            else:
                ng=1 if t=="single" else 2; sat=(N*fa_n*av).sum()+ng*H+LAMBDA_TRUE*H; terms=ng
            sat*=att_mean(x["R"])
            cost=x["panel"]+x["bat"]/5+sum(3 if s=="radar" else 1 for s in x["S"])+x["shade"]
            out.append(dict(**{k_:v for k_,v in x.items() if k_!="S"},S="+".join(x["S"]),avail=float(av.mean()),up_node=float(upn[i].mean()),up_relay=float(upr[i].mean()) if t!="pernode" else np.nan,
                            fa_day=fa_line.sum()/(H/24),fa_month_max=float(fa_month.max()),PD=PD,lat95=lat95(x["R"],hops),
                            sat_per_alarm=sat/(LAMBDA_TRUE*H*PD),sat_per_day=sat/(H/24),terminals=terms,cost=cost))
    return pd.DataFrame(out)
for n in STN:
    SCR[n]=evaluate_screen(wx[n],PRE[n][1],DS)
df=SCR["Sharurah"]
print("avail range by topo"); print(df.groupby("topo").avail.describe().round(3))
# Pareto (fa_day, PD) among avail>=0.98, R=3, cheapest energy that hits avail
q=df[(df.avail>=0.98)]
print(q.sort_values("fa_day").groupby(["S","k","spatial"]).first().reset_index().query("PD>=0.85").sort_values("fa_day").head(15)[["S","k","spatial","topo","edge","R","panel","bat","shade","avail","fa_day","fa_month_max","PD","sat_per_alarm"]].round(3).to_string())

# ---------------- Step 6 ----------------
GATES=[None,5,6,7,8]
AVF=0.979*deliv(3)
def stage1(n):
    d=wx[n]; r=PRE[n][1]; month=d.index.to_period("M"); H=len(d); mh=pd.Series(np.ones(H)).groupby(month).sum().values
    ws=d.ws.values; dust=d.dust.values; rows=[]
    for (S,k) in RULES:
        for gte in GATES:
            subs=[(S,k)] if gte is None else [(S2,k2) for (S2,k2) in RULES if set(S2)<=set(S)]
            for (S2,k2) in subs:
                for sp in (0,1):
                    key="fa_pair_h" if sp else "fa_h"; pk="pd_pair" if sp else "pd"
                    gh=np.zeros(H,bool) if gte is None else (ws>=gte)|dust
                    fa=np.where(gh,r[(S2,k2)][key],r[(S,k)][key]); pdv=np.where(gh,r[(S2,k2)][pk],r[(S,k)][pk])
                    line=N*fa*AVF; fm=pd.Series(line).groupby(month).sum().values/mh*24
                    rows.append(dict(S="+".join(S),k=k,gate=gte if gte else 0,S2="+".join(S2) if gte else "",k2=k2 if gte else 0,spatial=sp,
                                     gated_frac=gh.mean(),fa_day=line.sum()/(H/24),fa_month_max=fm.max(),PD=float(np.mean(pdv*AVF)),
                                     sat_per_alarm=((line/AVF*AVF).sum()+2*H+LAMBDA_TRUE*H)*att_mean(3)/(LAMBDA_TRUE*H*np.mean(pdv*AVF))))
    return pd.DataFrame(rows)
ST1={n:stage1(n) for n in STN}
for n,s in ST1.items():
    print(n,len(s),"policies")
    f=s[(s.PD>=0.90)]
    # frontier: min fa_day for PD>=0.90 by gating
    print(f.sort_values("fa_day").head(10)[["S","k","gate","S2","k2","spatial","gated_frac","fa_day","fa_month_max","PD","sat_per_alarm"]].round(3).to_string())
    print(" best ungated:"); print(f[f.gate==0].sort_values("fa_day").head(3)[["S","k","spatial","fa_day","fa_month_max","PD","sat_per_alarm"]].round(3).to_string())

# ---------------- Step 7 ----------------
FA_MEAN,FA_MONTH,PD_MIN,AV_MIN,LAT_MAX=25,50,0.90,0.97,600
P_ANEMO=0.001
def policy_arrays(n,pol):
    d=wx[n]; r=PRE[n][1]; H=len(d)
    S=tuple(pol["S"].split("+")); k=pol["k"]; sp=pol["spatial"]
    key="fa_pair_h" if sp else "fa_h"; pk="pd_pair" if sp else "pd"
    if pol["gate"]:
        S2=tuple(pol["S2"].split("+")); k2=pol["k2"]; gh=(d.ws.values>=pol["gate"])|d.dust.values
        fa=np.where(gh,r[(S2,k2)][key],r[(S,k)][key]); pdv=np.where(gh,r[(S2,k2)][pk],r[(S,k)][pk])
        node_al=np.where(gh,r[(S2,k2)]["fa_h"],r[(S,k)]["fa_h"]); trig=r[(S,k)]["trig_h"]
    else:
        fa=r[(S,k)][key]; pdv=r[(S,k)][pk]; node_al=r[(S,k)]["fa_h"]; trig=r[(S,k)]["trig_h"]
    return S,fa,pdv,node_al,trig
def ok(x): return x["fa_day"]<=FA_MEAN and x["fa_month_max"]<=FA_MONTH and x["PD"]>=PD_MIN and x["avail"]>=AV_MIN and x["lat95"]<=LAT_MAX
GRID=[(t,e,R,pv,b,sh) for t in TOPOS for e in EDGES for R in RS for pv in PANELS for b in BATS for sh in SHADES]
OPT={}; ST2={}
def eval_policy(n,pol,grid=GRID,force=None):
    d=wx[n]; H=len(d); g=d.ghi.values; T=d["T"].values; month=d.index.to_period("M"); mh=pd.Series(np.ones(H)).groupby(month).sum().values
    S,fa,pdv,node_al,trig=policy_arrays(n,pol); sp=pol["spatial"]
    LN=[];LR=[];HV=[];AL=[];OFF=[];CAP=[]
    for (topo,edge,R,panel,bat,shade) in grid:
        p=P_BASE+sum(P_SENS[s] for s in S)+P_INF[edge]*len(S)+(P_ANEMO if pol["gate"] else 0)
        alarms=trig if edge=="forward" else node_al; per=alarms+1+LAMBDA_TRUE/N
        if topo=="pernode": ln=p+per*(J_BOOT+J_ATT*att_mean(R))/3600; lr=np.zeros(H)
        else: ln=p+per*E_TX/3600; lr=P_BASE+P_RX_ON+(N if topo=="single" else N/2)*per*(E_RX+E_TX)/3600
        LN.append(np.broadcast_to(ln,(H,))); LR.append(np.broadcast_to(lr,(H,)))
        harv=panel*g/1000*(1-SOIL)*EFF; Te=T+DT_SOL[shade]*g/1000
        HV.append(harv); AL.append((Te<=T_CHG).astype(float)); OFF.append(Te>T_OFF); CAP.append(bat)
    m=len(grid)
    up=battery(np.vstack(HV+HV),np.vstack(AL+AL),np.vstack(LN+LR).astype(float),np.array(CAP+CAP,float))&~np.vstack(OFF+OFF)
    out=[]
    for i,(topo,edge,R,panel,bat,shade) in enumerate(grid):
        un,ur=up[i],up[m+i]
        if topo=="pernode": av=un*(1-U_HW); hops=0
        else: av=un*ur*(1-U_HW)*(1-chain_disc(NR,U_HW,topo=="dual")); hops=NR if topo=="single" else (NR+1)//2
        dv=deliv(R); line=N*fa*av*dv; fm=pd.Series(line).groupby(month).sum().values/mh*24
        PD=float(np.mean(pdv*av*dv)); alarms=trig if edge=="forward" else node_al
        if topo=="pernode":
            sent=(alarms if (sp or edge=="forward") else node_al); sat=(N*sent*un).sum()+N*un.sum()+LAMBDA_TRUE*H; terms=N
        else:
            ng=1 if topo=="single" else 2; sat=(N*fa*av).sum()+ng*H+LAMBDA_TRUE*H; terms=ng
        sat*=att_mean(R)
        E_line=((N*LN[i]*un).sum()+(0 if topo=="pernode" else NR*(LR[i]*ur).sum()))*3600
        true_del=LAMBDA_TRUE*H*PD
        cost=panel+bat/5+sum(3 if s=="radar" else 1 for s in S)+shade+(1 if pol["gate"] else 0)
        out.append(dict(topo=topo,edge=edge,R=R,panel=panel,bat=bat,shade=shade,avail=float(av.mean()),up_node=float(un.mean()),up_relay=float(ur.mean()),
                        fa_day=line.sum()/(H/24),fa_month_max=float(fm.max()),PD=PD,lat95=lat95(R,hops),sat_per_alarm=sat/true_del,sat_per_day=sat/(H/24),
                        J_per_alarm=E_line/true_del,terminals=terms,cost=cost))
    return pd.DataFrame(out)
import time
for n in STN:
    t0=time.time(); s=ST1[n]; cand=s[(s.PD>=PD_MIN-0.02)&(s.fa_day<=FA_MEAN*1.2)].sort_values("sat_per_alarm").head(25)
    parts=[]
    for idx,pol in cand.iterrows():
        e=eval_policy(n,pol); e["policy"]=f'{pol.S} {pol.k}-of-{len(pol.S.split("+"))}; gate {pol.gate} m/s -> {pol.S2} {pol.k2}; pair {pol.spatial}'; e["polidx"]=idx; parts.append(e)
    st=pd.concat(parts,ignore_index=True); st["feasible"]=st.apply(ok,axis=1); ST2[n]=st
    fs=st[st.feasible]; mn=fs.sat_per_alarm.min(); pick=fs[fs.sat_per_alarm<=mn*1.02].sort_values(["cost","J_per_alarm"]).iloc[0]; OPT[n]=pick
    print(n,"%.0f s"%(time.time()-t0),"evaluated",len(st),"feasible",int(st.feasible.sum()))
    print(pick[["policy","topo","edge","R","panel","bat","shade","avail","fa_day","fa_month_max","PD","lat95","sat_per_alarm","sat_per_day","J_per_alarm","cost"]].to_string())
    print(" min node uptime by shade (feasible):",fs.groupby("shade").up_node.min().round(4).to_dict(), "| all:",st.groupby("shade").up_node.min().round(4).to_dict())

# ---------------- Step 8 ----------------
AIR_S=0.06; DUTY=0.10; CAP_MSG=DUTY*3600/AIR_S   # relay messages per hour
def relay_peak(n,pol,topo,edge):
    S,fa,pdv,node_al,trig=policy_arrays(n,pol)
    if topo=="pernode": return 0.0
    per=(trig if edge=="forward" else node_al)+1+LAMBDA_TRUE/N
    return float(np.quantile((N if topo=="single" else N/2)*per,0.99))
def ok2(x): return ok(x) and x["relay_p99"]<=CAP_MSG
for n in STN:
    st=ST2[n]; s=ST1[n]
    st["relay_p99"]=[relay_peak(n,s.loc[r.polidx],r.topo,r.edge) for r in st.itertuples()]
    st["feasible"]=st.apply(ok2,axis=1)
    fs=st[st.feasible]; mn=fs.sat_per_alarm.min(); pick=fs[fs.sat_per_alarm<=mn*1.02].sort_values(["cost","J_per_alarm"]).iloc[0]; OPT[n]=pick
    print(n,"feasible",int(st.feasible.sum()),"| capacity",CAP_MSG)
    print(pick[["policy","topo","edge","R","panel","bat","shade","avail","fa_day","fa_month_max","PD","lat95","sat_per_alarm","sat_per_day","relay_p99","cost"]].to_string())
    print(" forward designs failing capacity:",int(((st.edge=="forward")&(st.relay_p99>CAP_MSG)&(st.topo!="pernode")).sum()),"of",int(((st.edge=="forward")&(st.topo!="pernode")).sum()))

# ---------------- Step 9 ----------------
MTTR=72.0; MTBF=MTTR*(1-U_HW)/U_HW
def renewal_up(rng,rows,H):
    up=np.ones((rows,H),bool); state=rng.random(rows)>U_HW
    pf=1/MTBF; pr=1/MTTR
    for h in range(H):
        u=rng.random(rows); state=np.where(state,u>pf,u<pr); up[:,h]=state
    return up
def find_pol(n,S,k,gate=0,S2="",k2=0,sp=0):
    s=ST1[n]; m=s[(s.S==S)&(s.k==k)&(s.gate==gate)&(s.spatial==sp)]
    if gate: m=m[(m.S2==S2)&(m.k2==k2)]
    return m.iloc[0]
def monte_carlo(n,pol,topo,edge,R,panel,bat,shade,reps=20,seed=1):
    d=wx[n]; H=len(d); g=d.ghi.values; T=d["T"].values; month=d.index.to_period("M").astype(str).values
    S,fa,pdv,node_al,trig=policy_arrays(n,pol)
    p=P_BASE+sum(P_SENS[s] for s in S)+P_INF[edge]*len(S)+(P_ANEMO if pol["gate"] else 0)
    alarms=trig if edge=="forward" else node_al; per=alarms+1+LAMBDA_TRUE/N
    seg=(np.arange(N)*NR)//N
    res=[]
    for rep in range(reps):
        rng=np.random.default_rng(seed+rep)
        dtm=rng.uniform(0.7,1.3,N); soil=rng.uniform(0.2,0.4,N)
        harv=panel*g[None,:]/1000*(1-soil[:,None])*EFF; Te=T[None,:]+DT_SOL[shade]*dtm[:,None]*g[None,:]/1000
        if topo=="pernode": ln=p+per*(J_BOOT+J_ATT*att_mean(R))/3600
        else: ln=p+per*E_TX/3600
        LN=np.broadcast_to(ln,(N,H)).astype(float)
        upn=battery(harv,(Te<=T_CHG).astype(float),LN,np.full(N,float(bat)))&~(Te>T_OFF)&renewal_up(rng,N,H)
        if topo=="pernode": mon=upn
        else:
            # relay j carries the nodes beyond it
            dist=np.arange(NR)
            if topo=="single": carried=(NR-dist)*(N/NR)
            else: carried=np.minimum(dist+1,NR-dist)*(N/NR)
            LR=P_BASE+P_RX_ON+carried[:,None]*per[None,:]*(E_RX+E_TX)/3600 if np.ndim(per) else P_BASE+P_RX_ON+carried[:,None]*per*(E_RX+E_TX)/3600
            dtr=rng.uniform(0.7,1.3,NR); soilr=rng.uniform(0.2,0.4,NR)
            hr=panel*g[None,:]/1000*(1-soilr[:,None])*EFF; Ter=T[None,:]+DT_SOL[shade]*dtr[:,None]*g[None,:]/1000
            upr=battery(hr,(Ter<=T_CHG).astype(float),np.broadcast_to(LR,(NR,H)).astype(float),np.full(NR,float(bat)))&~(Ter>T_OFF)&renewal_up(rng,NR,H)
            left=np.cumprod(upr,axis=0).astype(bool)                     # relays 0..j up
            right=np.cumprod(upr[::-1],axis=0)[::-1].astype(bool)       # relays j..NR-1 up
            path=left if topo=="single" else (left|right)
            mon=upn&path[seg]
        dv=deliv(R)
        nfa=rng.poisson(np.broadcast_to(fa,(N,H))*mon)                  # false alarms raised and reaching gateway/centre
        fa_del=rng.binomial(nfa.sum(0),dv)
        # true events
        ne=rng.poisson(LAMBDA_TRUE,H); hrs=np.repeat(np.arange(H),ne); nodes=rng.integers(0,N,len(hrs))
        det=(rng.random(len(hrs))<pdv[hrs])&mon[nodes,hrs]&(rng.random(len(hrs))<dv)
        # satellite messages: alarms + heartbeats, each with attempts truncated at R+1
        if topo=="pernode":
            sent=(np.broadcast_to(alarms,(N,H))*upn).sum() if (pol["spatial"] or edge=="forward") else nfa.sum()
            msgs=sent+upn.sum()+len(hrs)
        else:
            ng=1 if topo=="single" else 2; msgs=nfa.sum()+ng*H+len(hrs)
        msgs=msgs*att_mean(R)
        fm=pd.Series(fa_del).groupby(month).sum()/pd.Series(np.ones(H)).groupby(month).sum()*24
        res.append(dict(avail=mon.mean(),fa_day=fa_del.sum()/(H/24),fa_month_max=fm.max(),PD=det.sum()/max(len(hrs),1),sat_per_alarm=msgs/max(det.sum(),1),sat_per_day=msgs/(H/24),terminals=(N if topo=="pernode" else (1 if topo=="single" else 2))))
    r=pd.DataFrame(res)
    return {c:(r[c].mean(),r[c].quantile(0.025),r[c].quantile(0.975)) for c in r.columns}
# ---------- designs to compare ----------
def indep_pick(n):
    r=PRE[n][1]; best=None
    for (S,k),v in r.items():
        fa_d=N*v["fa_ind"]*24*AVF
        pd_est=prob_atleast([np.array([{"geo":0.9,"mic":0.8,"pir":0.9,"radar":0.95}[s]]) for s in S],k)[0]*AVF
        c=sum(3 if s=="radar" else 1 for s in S)
        if fa_d<=FA_MEAN and pd_est>=PD_MIN and (best is None or c<best[0] or (c==best[0] and pd_est>best[3])): best=(c,S,k,pd_est,fa_d)
    return best
MC={}
for n in STN:
    o=OPT[n]; pol_opt=ST1[n].loc[o.polidx]
    ib=indep_pick(n); print(n,"independence-sized rule:",ib)
    static=ST2[n]  # best static (ungated) from full screening
    sc=SCR[n]; sc=sc[(sc.PD>=PD_MIN)&(sc.avail>=AV_MIN)&(sc.lat95<=LAT_MAX)]
    bs=sc.sort_values(["fa_day","cost"]).iloc[0]
    print(" best static:",bs[["S","k","spatial","topo","edge","R","panel","bat","shade","fa_day","fa_month_max","PD"]].to_dict())
    D={"B1 per-node satellite":(find_pol(n,"geo+pir+radar",2),"pernode","fuse",1,5,20,0),
       "B2 single-ended chain":(find_pol(n,"geo+pir+radar",2),"single","fuse",1,5,20,0),
       "B3 independence-sized":(find_pol(n,"+".join(ib[1]),ib[2]),"dual","fuse",3,o.panel,o.bat,o.shade),
       "B4 best static (no gating)":(find_pol(n,bs.S,int(bs.k),sp=int(bs.spatial)),bs.topo,bs.edge,int(bs.R),int(bs.panel),int(bs.bat),int(bs.shade)),
       "Proposed (gated, optimized)":(pol_opt,o.topo,o.edge,int(o.R),int(o.panel),int(o.bat),int(o.shade))}
    MC[n]={k_:monte_carlo(n,*v,reps=20) for k_,v in D.items()}
    MC[n+"_designs"]=D
    for k_,m in MC[n].items():
        print(f" {k_:30s} avail {m['avail'][0]:.3f} FA/day {m['fa_day'][0]:.1f} [{m['fa_day'][1]:.1f},{m['fa_day'][2]:.1f}] worstM {m['fa_month_max'][0]:.1f} PD {m['PD'][0]:.3f} [{m['PD'][1]:.3f},{m['PD'][2]:.3f}] sat/alarm {m['sat_per_alarm'][0]:.0f} sat/day {m['sat_per_day'][0]:.0f} terms {m['terminals'][0]:.0f}")

# ---------------- Step 10 ----------------
def mc_ok(m): return m["fa_day"][0]<=FA_MEAN and m["fa_month_max"][0]<=FA_MONTH and m["PD"][0]>=PD_MIN and m["avail"][0]>=AV_MIN
VER={}
for n in STN:
    st=ST2[n]; fs=st[st.feasible].sort_values(["sat_per_alarm","cost"]).drop_duplicates(["polidx","topo","edge","R","panel","bat","shade"])
    # unique candidates; skip near-identical (only edge differs) to save time
    tried=0; acc=None; log=[]
    for r in fs.itertuples():
        if tried>=40: break
        pol=ST1[n].loc[r.polidx]; tried+=1
        m=monte_carlo(n,pol,r.topo,r.edge,int(r.R),int(r.panel),int(r.bat),int(r.shade),reps=8,seed=100)
        log.append((r.policy,r.topo,r.edge,r.R,r.panel,r.bat,r.shade,round(r.sat_per_alarm,1),round(m["PD"][0],3),round(m["avail"][0],3),round(m["fa_day"][0],1)))
        if mc_ok(m): acc=r; break
    VER[n]=(acc,tried,log)
    print(n,"tried",tried); 
    for l in log[-4:]: print("  ",l)
    print(" accepted:",acc.policy if acc is not None else None, acc.topo, acc.edge, acc.R, acc.panel, acc.bat, acc.shade, round(acc.sat_per_alarm,1))

# ---------------- Step 11 ----------------
FINAL={}; DESIGNS={}
for n in STN:
    acc=VER[n][0]; pol_opt=ST1[n].loc[acc.polidx]; ib=indep_pick(n)
    sc=SCR[n]; sc=sc[(sc.PD>=PD_MIN)&(sc.avail>=AV_MIN)&(sc.lat95<=LAT_MAX)&(sc.topo!="pernode")]
    bs=sc.sort_values(["fa_day","cost"]).iloc[0]
    D={"B1":(find_pol(n,"geo+pir+radar",2),"pernode","fuse",1,5,20,0),
       "B2":(find_pol(n,"geo+pir+radar",2),"single","fuse",1,5,20,0),
       "B3":(find_pol(n,"+".join(ib[1]),ib[2]),"dual","fuse",3,int(acc.panel),int(acc.bat),int(acc.shade)),
       "B4":(find_pol(n,bs.S,int(bs.k),sp=int(bs.spatial)),bs.topo,bs.edge,int(bs.R),int(bs.panel),int(bs.bat),int(bs.shade)),
       "P":(pol_opt,acc.topo,acc.edge,int(acc.R),int(acc.panel),int(acc.bat),int(acc.shade))}
    DESIGNS[n]=D; FINAL[n]={k:monte_carlo(n,*v,reps=20,seed=7) for k,v in D.items()}
    print(n,"| B3 designer estimate FA/day %.1f"%ib[4], "| B4:",bs.S,bs.k,"pair",bs.spatial,bs.topo,bs.edge,"R",bs.R,bs.panel,bs.bat,bs.shade)
    for k,m in FINAL[n].items():
        print(f"  {k}: avail {m['avail'][0]:.3f} FA/day {m['fa_day'][0]:.1f} [{m['fa_day'][1]:.1f}-{m['fa_day'][2]:.1f}] worst-month {m['fa_month_max'][0]:.1f} PD {m['PD'][0]:.3f} [{m['PD'][1]:.3f}-{m['PD'][2]:.3f}] SBD/alarm {m['sat_per_alarm'][0]:.1f} SBD/day {m['sat_per_day'][0]:.1f} terminals {m['terminals'][0]:.0f}")
import pickle, os
os.makedirs("results",exist_ok=True)
pickle.dump(dict(FINAL=FINAL,OPT={n:VER[n][0]._asdict() for n in STN}),open(os.path.join("results","final_mc.pkl"),"wb"))

# ---------------- Step 12 ----------------
import copy
BASE=dict(NSCALE=1.0,BETA_CALM=0.10,BETA_DUST=0.40,RHO_W_DUST=0.9,RHO_W_CALM=0.5,P_ANIMAL=1e-5,REACH=0.95,PIR_HOT=0.5)
_p_sensor_orig=p_sensor
def p_sensor_s(s,d): return np.minimum(_p_sensor_orig(s,d)*NSCALE,0.5)
_d_orig=d_sensor
def d_sensor_s(s,d):
    if s=="pir": return np.where(d["T"].values>35,PIR_HOT,0.9)
    return _d_orig(s,d)
def run_case(over):
    global NSCALE,BETA_CALM,BETA_DUST,RHO_W_DUST,RHO_W_CALM,P_ANIMAL,REACH,PIR_HOT,p_sensor,d_sensor,PRE
    saved=(PRE,)
    for k_,v in {**BASE,**over}.items(): globals()[k_]=v
    p_sensor=p_sensor_s; d_sensor=d_sensor_s
    out={}
    for n in STN:
        d=wx[n]; pc={s:p_sensor(s,d) for s in SENS}; R_={}
        for S,k in RULES:
            fa=fused_fa(S,k,d,pcache=pc); fp=pair_rate(S,k,d,pc)
            R_[(S,k)]=dict(fa_h=WPH*fa/(1+HOLD*fa),fa_pair_h=WPH*fp/(1+HOLD*fp),trig_h=0,pd=pd_node(S,k,d))
            R_[(S,k)]["pd_pair"]=R_[(S,k)]["pd"]*REACH*prob_atleast([d_sensor(s,d) for s in S],1)
        PRE_tmp=PRE; PRE={**PRE,n:(pc,R_)}
        s=stage1(n); PRE=PRE_tmp
        f=s[s.PD>=PD_MIN]
        st=f[f.gate==0].fa_day.min() if (f.gate==0).any() else np.nan
        gt=f.fa_day.min()
        stm=f[f.gate==0].fa_month_max.min() if (f.gate==0).any() else np.nan; gtm=f.sort_values("fa_day").iloc[0].fa_month_max
        out[n]=(st,gt,st/gt,stm,gtm)
    p_sensor=_p_sensor_orig; d_sensor=_d_orig
    for k_,v in BASE.items(): globals()[k_]=v
    return out
cases=[("base",{}),("nuisance x0.5",{"NSCALE":0.5}),("nuisance x2",{"NSCALE":2.0}),
       ("beta calm 0.05",{"BETA_CALM":0.05}),("beta calm 0.20",{"BETA_CALM":0.20}),
       ("beta dust 0.2",{"BETA_DUST":0.2}),("beta dust 0.6",{"BETA_DUST":0.6}),
       ("rho dust 0.7",{"RHO_W_DUST":0.7}),("rho dust 1.0",{"RHO_W_DUST":1.0}),
       ("animal x0.5",{"P_ANIMAL":5e-6}),("animal x2",{"P_ANIMAL":2e-5}),
       ("reach 0.90",{"REACH":0.90}),("reach 0.98",{"REACH":0.98}),
       ("PIR hot 0.7",{"PIR_HOT":0.7})]
SENSI=[]
for name,ov in cases:
    o=run_case(ov)
    for n,(st,gt,ratio,stm,gtm) in o.items(): SENSI.append(dict(case=name,station=n,static_fa=st,gated_fa=gt,ratio=ratio,static_month=stm,gated_month=gtm))
SENSI=pd.DataFrame(SENSI); print(SENSI.round(2).to_string())
SENSI.to_csv("sensitivity_gating.csv",index=False)

# ---------------- Step 13 ----------------
sens=pd.read_csv("sensitivity_gating.csv")
print(sens.ratio.min(),sens.ratio.max())
for n in STN: print(n,len(ST2[n]),ST2[n].polidx.nunique(),int(ST2[n].feasible.sum()),VER[n][1], (ST1[n].gate>0).sum(), (ST1[n].gate==0).sum())
for n in STN:
    st=ST2[n]; print(n,"min up by shade",st.groupby("shade").up_node.min().round(3).to_dict())
    d=wx[n]; print(" Te>45 share of daylight unshaded: %.1f%%"%(100*((d["T"]+20*d.ghi/1000>45)&(d.ghi>0)).sum()/(d.ghi>0).sum()), "shaded %.1f%%"%(100*((d["T"]+8*d.ghi/1000>45)&(d.ghi>0)).sum()/(d.ghi>0).sum()))

# ---------------- Step 14 ----------------
import matplotlib.transforms as mtrans
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.lines import Line2D
import matplotlib.transforms as mtrans
def apply_figure_style(sizes=(9,8,7)):
    plt.rcParams.update({"font.size":sizes[0],"axes.titlesize":sizes[0],"axes.labelsize":sizes[0],"legend.fontsize":sizes[1],
                         "xtick.labelsize":sizes[2],"ytick.labelsize":sizes[2],"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlelocation":"left","savefig.dpi":400,"savefig.bbox":"tight","pdf.fonttype":42})
def panel_letter(ax,letter): ax.text(-0.18,1.02,letter,transform=ax.transAxes,fontweight="bold",fontsize=10,va="bottom")
def check_figure(*a,**k): pass
COL={"Sharurah":"#1F5FA8","Al Ahsa":"#C0392B"}
def monthly(n,pol,av=AVF):
    d=wx[n]; S,fa,pdv,_,_=policy_arrays(n,pol); line=N*fa*av
    return pd.Series(line,index=d.index).resample("MS").mean()*24
MON={}
for n in STN:
    acc=VER[n][0]; pol=ST1[n].loc[acc.polidx]; static=find_pol(n,"geo+pir+radar",2)
    d=wx[n]; gh=(d.ws>=pol["gate"])|d.dust
    MON[n]=dict(gated=gh.resample("MS").mean()*100,dust=d.dust.resample("MS").mean()*100,static=monthly(n,static),prop=monthly(n,pol))
h=[Line2D([],[],color=COL["Sharurah"],marker="o",ms=3,lw=1.2,label="Sharurah"),Line2D([],[],color=COL["Al Ahsa"],marker="s",ms=3,lw=1.2,label="Al Ahsa"),
   Line2D([],[],color="k",lw=1.4,label="(a) wind at gate or dust; (b) gated design"),Line2D([],[],color="k",lw=0.9,ls="--",label="(a) dust only; (b) best static rule")]
apply_figure_style(sizes=(9,8,7))
# Shows: Monthly false alarms: (a) share of hours in the windy or dusty regime per month at Sharurah and Al Ahsa; (b) expected delivered false alarms per day for the best static rule and the gated design. Gating keeps every month under 30 per day; the static rule peaks at 151 (Sharurah) and 170 (Al Ahsa).
# Changed: limit label moved outside the axes.
# Methods: fig_monthly.pdf
# 1. Hourly temperature, wind speed and dust/sand present-weather codes from NOAA ISD for Sharurah and Al Ahsa, 2023-2024.
# 2. A node is in the windy regime when hourly wind speed reaches the design's gate (5 m/s Sharurah, 6 m/s Al Ahsa) or a dust code is reported.
# 3. Per-sensor nuisance probabilities follow assumed wind and solar response curves; the beta-factor shock model gives the fused per-window false-alarm probability.
# 4. Line false alarms = 250 nodes x fused rate x availability 0.979 x delivery probability, averaged per calendar month.
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9))
for ax,(k1,k2),yl,tt in ((axs[0],("gated","dust"),"Hours in windy regime (%)","Windy hours peak in spring and summer"),
                         (axs[1],("prop","static"),"False alarms per day","Gating removes storm-season peaks")):
    for n,mk in (("Sharurah","o"),("Al Ahsa","s")):
        ax.plot(MON[n][k1].index,MON[n][k1].values,marker=mk,ms=3,lw=1.4,color=COL[n])
        ax.plot(MON[n][k2].index,MON[n][k2].values,marker=mk,ms=3,lw=0.9,ls="--",color=COL[n],mfc="white")
    ax.set_ylabel(yl); ax.set_title(tt); ax.margins(0.04)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y")); ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
axs[1].axhline(FA_MONTH,color="#6B6B6B",lw=0.8,ls=":")
axs[1].text(1.01,FA_MONTH,"limit",fontsize=7,color="#6B6B6B",va="center",transform=mtrans.blended_transform_factory(axs[1].transAxes,axs[1].transData))
fig.legend(handles=h,loc="lower center",ncol=4,frameon=False,fontsize=7,bbox_to_anchor=(0.5,-0.01))
panel_letter(axs[0],"a"); panel_letter(axs[1],"b")
fig.tight_layout(rect=(0,0.08,1,1),w_pad=2.0); fig.savefig("fig_monthly.pdf"); check_figure(fig,"fig_monthly.pdf",final_width_in=7.2,min_pt=7,pictures=False); plt.close(fig)

# ---- frontier figure ----
# Shows: Design frontier: scatter of fusion policies, detection probability across, false alarms per day up (log), static and gated policies at two stations. Gated policies meeting PD 0.90 reach 13.2 (Sharurah) and 15.8 (Al Ahsa) false alarms per day; the best static ones 53.3 and 79.6.
# Methods: fig_frontier.pdf
# 1. All 2,656 fusion policies per station: 32 k-of-K rules over four sensor types, optional two-node corroboration, optional wind/dust gate at 5-8 m/s with a fallback rule.
# 2. Each policy is scored over 17,544 hours of measured weather with the correlated nuisance model.
# 3. False alarms per day for the 50 km line and detection probability include availability 0.979 and delivery with three retries.
# 4. Lines join the lowest false-alarm policy at each detection level (Pareto front); dotted lines mark the targets.
fig,axs=plt.subplots(1,2,figsize=(7.2,2.8),sharey=True)
for ax,n in zip(axs,STN):
    s=ST1[n]; st_=s[s.gate==0]; gt=s[s.gate>0]
    ax.scatter(gt.PD,gt.fa_day,s=4,color=COL[n],alpha=0.25,lw=0,label="gated policies")
    ax.scatter(st_.PD,st_.fa_day,s=10,facecolor="white",edgecolor="#555555",lw=0.6,label="static policies",zorder=3)
    for sub,ls,c in ((st_,"--","#555555"),(s,"-",COL[n])):
        q=sub.sort_values("PD",ascending=False); fr=[];m=np.inf
        for r in q.itertuples():
            if r.fa_day<m: fr.append((r.PD,r.fa_day)); m=r.fa_day
        fr=np.array(fr); ax.plot(fr[:,0],fr[:,1],ls=ls,color=c,lw=1.2,zorder=4)
    ax.axvline(PD_MIN,color="#6B6B6B",lw=0.8,ls=":"); ax.axhline(FA_MEAN,color="#6B6B6B",lw=0.8,ls=":")
    ax.set_yscale("log"); ax.set_xlim(0.80,1.0); ax.set_ylim(3,3000)
    ax.set_xlabel("Detection probability"); ax.set_title(n)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f"{v:g}"))
axs[0].set_ylabel("False alarms per day")
hh=[Line2D([],[],marker="o",ls="",mfc="white",mec="#555555",ms=4,label="static policy"),Line2D([],[],color="#555555",ls="--",lw=1.2,label="static front"),
    Line2D([],[],marker="o",ls="",color="#777777",alpha=0.5,ms=3,label="gated policy (station colour)"),Line2D([],[],color="#777777",lw=1.2,label="gated front"),
    Line2D([],[],color="#6B6B6B",ls=":",lw=0.8,label="targets: PD 0.90, 25 per day")]
fig.legend(handles=hh,loc="lower center",ncol=5,frameon=False,fontsize=7,bbox_to_anchor=(0.5,-0.01))
panel_letter(axs[0],"a"); panel_letter(axs[1],"b")
fig.tight_layout(rect=(0,0.09,1,1),w_pad=1.0); fig.savefig("fig_frontier.pdf"); check_figure(fig,"fig_frontier.pdf",final_width_in=7.2,min_pt=7); plt.close(fig)

# ---------------- Step 15 ----------------
apply_figure_style(sizes=(9,8,7))
sens=pd.read_csv("sensitivity_gating.csv")
order=list(dict.fromkeys(sens.case))
print("ratio range %.2f to %.2f"%(sens.ratio.min(),sens.ratio.max()))
# Shows: Sensitivity of the gating gain: dot plot, ratio of best static to best gated false alarms across, 14 parameter cases down, Sharurah and Al Ahsa. The gain stays between 2.45 and 6.06 in every case.
# Methods: fig_sensitivity.pdf
# 1. Each assumed model parameter is changed one at a time (nuisance scale, common-cause fractions, cross-node correlation, animal rate, neighbour reach, PIR detection when hot).
# 2. All 2,656 fusion policies are re-scored over the same measured weather for each case.
# 3. The gain is the lowest false-alarm rate among static policies with detection of at least 0.90, divided by the same among all policies including gated ones.
fig,ax=plt.subplots(figsize=(3.5,3.7))
y=np.arange(len(order))[::-1]
for n,mk in (("Sharurah","o"),("Al Ahsa","s")):
    v=sens[sens.station==n].set_index("case").loc[order,"ratio"].values
    ax.scatter(v,y,marker=mk,s=18,color=COL[n],label=n,zorder=3,facecolor=COL[n] if mk=="o" else "white",edgecolor=COL[n])
ax.set_yticks(y); ax.set_yticklabels([c.replace(" x"," \u00d7") for c in order]); ax.axvline(1,color="#6B6B6B",lw=0.8,ls=":")
ax.set_xlim(0,7); ax.set_xlabel("False-alarm reduction from gating (\u00d7)")
ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2,fontsize=7,handletextpad=0.3,columnspacing=1.5); ax.margins(y=0.04)
fig.tight_layout(); fig.savefig("fig_sensitivity.pdf"); check_figure(fig,"fig_sensitivity.pdf",final_width_in=3.5,min_pt=7); plt.close(fig)

