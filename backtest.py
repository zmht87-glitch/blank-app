import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

SYMS = ['ES','NQ','ZT','ZN','ZB']
SPEC = {'ES':(50,.25),'NQ':(20,.25),'ZT':(2000,1/256),'ZN':(1000,1/64),'ZB':(1000,1/32)}

@st.cache_data(ttl=3600)
def bars(s, interval, period):
    d=yf.Ticker(s+'=F').history(interval=interval,period=period,auto_adjust=False)
    d=d[['Open','High','Low','Close']].dropna()
    idx=pd.to_datetime(d.index,utc=True)
    if interval=='1d':
        idx=pd.to_datetime(d.index.date,utc=True)+pd.Timedelta(days=1,hours=6)
    else:
        idx=idx+pd.Timedelta(minutes=15 if interval=='15m' else 60)
    d.index=idx
    return d[~d.index.duplicated()].sort_index().loc[:pd.Timestamp.now(tz='UTC')]

def technical(d):
    c=d.Close
    ma=pd.concat([c.rolling(k).mean() for k in (20,50,200)],axis=1)
    delta=c.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rsi=100-100/(1+gain/loss)
    hi=d.High.shift(2).where(d.High.shift(2)==d.High.rolling(5).max()).ffill()
    lo=d.Low.shift(2).where(d.Low.shift(2)==d.Low.rolling(5).min()).ffill()
    above=c.gt(ma.max(axis=1)) & ma.notna().all(axis=1)
    below=c.lt(ma.min(axis=1)) & ma.notna().all(axis=1)
    state=np.where(above & (rsi>50),1,np.where(below & (rsi<50),-1,0))
    return pd.DataFrame({'state':state,'low':lo,'high':hi},index=d.index)

def alerts(p,n,min_lag=.3,min_gap=.1):
    r=np.log(p).diff()
    result=pd.DataFrame(0,index=p.index,columns=p.columns)
    for a in p:
        for b in p:
            if a==b: continue
            x,y=r[a],r[b]
            cov=x.rolling(n).cov(y).shift(1); vx=x.rolling(n).var().shift(1); vy=y.rolling(n).var().shift(1)
            beta=cov/vx
            sd=(vy-cov*cov/vx).clip(lower=0)**.5
            z=(y-beta*x-(y.rolling(n).mean().shift(1)-beta*x.rolling(n).mean().shift(1)))/sd.replace(0,np.nan)
            rho=x.rolling(n).corr(y).shift(1)
            ab=x.shift(1).rolling(n).corr(y).shift(1).abs()
            ba=y.shift(1).rolling(n).corr(x).shift(1).abs()
            valid=(rho.abs()>=.6)&(ab>=min_lag)&(ab-ba>=min_gap)
            result[b]+=np.where(valid&(z<=-2),1,np.where(valid&(z>=2),-1,0))
    return np.sign(result)

def render():
    st.header('BACKTEST multi-timeframes')
    st.caption('Prototype exploratoire • W/D/H1/M15 • sans BOS • pivots 2+2 pour SL uniquement • données continues Yahoo')
    capital=st.number_input('Capital initial USD',min_value=1000,value=100000,step=1000)
    fee=st.number_input('Commission aller-retour par contrat USD',min_value=0.,value=5.)
    n=st.slider('Fenêtre divergence M15',30,120,60,key='bt_n')
    expiry=st.number_input('Validité divergence (bougies M15)',min_value=1,max_value=2000,value=96)
    if not st.button('Lancer le backtest'): return
    try:
        with st.spinner('Téléchargement des cinq futures...'):
            m={s:bars(s,'15m','60d') for s in SYMS}
            p=pd.concat({s:d.Close for s,d in m.items()},axis=1).dropna()
            if len(p)<400: raise ValueError('Historique commun insuffisant')
            sig=alerts(p,n)
            tech={}
            for s in SYMS:
                daily=bars(s,'1d','10y')
                weekly=daily.resample('W-SUN',label='right',closed='right').agg({'Open':'first','High':'max','Low':'min','Close':'last'}).dropna()
                weekly.index=weekly.index+pd.Timedelta(days=1)
                weekly=weekly.loc[:pd.Timestamp.now(tz='UTC')]
                h=bars(s,'1h','730d')
                if min(len(weekly),len(daily),len(h),len(m[s]))<201: raise ValueError('Historique SMA200 insuffisant : '+s)
                t=technical(m[s]).reindex(p.index)
                for name,d in [('W',weekly),('D',daily),('H1',h)]:
                    t[name]=technical(d).state.reindex(p.index,method='ffill')
                tech[s]=t
        st.subheader('Comparaison des filtres statistiques')
        comparisons=[]
        for label,lag,gap in [('Original',.3,.1),('Sans seuil retard',0.,.1),('Sans seuil écart',.3,0.),('Sans les deux seuils',0.,0.)]:
            test=alerts(p,n,lag,gap)
            for s in SYMS:
                active=0; start=-expiry; count=0; confirmed=0; expired=0; replaced=0
                t=tech[s]
                for i,side in enumerate(test[s].to_numpy()):
                    if active and i-start>=expiry:
                        expired+=1; active=0
                    if side:
                        count+=1
                        if active: replaced+=1
                        active=int(side); start=i
                    if active and all(t[k].iloc[i]==active for k in ['state','W','D','H1']):
                        confirmed+=1; active=0
                comparisons.append({'Test':label,'Future':s,'Alertes':count,'Confirmées':confirmed,'Expirées':expired,'Remplacées':replaced,'En attente':int(bool(active))})
        comparison=pd.DataFrame(comparisons)
        st.dataframe(comparison.groupby('Test',sort=False)[['Alertes','Confirmées','Expirées','Remplacées','En attente']].sum())
        with st.expander('Détail par future'):
            st.dataframe(comparison,hide_index=True)
        st.caption('Tests diagnostiques uniquement : confirmations SMA/RSI sur les quatre unités, sans simulation des ordres ni contrainte de capital. Les trades ci-dessous utilisent exclusivement les seuils originaux.')
        equity=float(capital); trades=[]; pos=None; pending=None
        waiting={}; diag={s:{k:0 for k in ['Alertes','W manquant','D manquant','H1 manquant','M15 manquant','Alignés','Expirés','SL invalide','Capital insuffisant','Entrées']} for s in SYMS}
        for i in range(1,len(p)):
            ts=p.index[i]
            for s in SYMS:
                side=int(sig[s].iloc[i])
                if side:
                    diag[s]['Alertes']+=1
                    waiting[s]=(side,i)
                if s in waiting:
                    side,start=waiting[s]
                    if i-start>=expiry:
                        diag[s]['Expirés']+=1; del waiting[s]; continue
                    t=tech[s].iloc[i]
                    for k,label in [('W','W'),('D','D'),('H1','H1'),('state','M15')]:
                        if t[k]!=side: diag[s][label+' manquant']+=1
                    if all(t[k]==side for k in ['state','W','D','H1']): diag[s]['Alignés']+=1
            if pos:
                s,side,entry,stop,target,qty,opened=pos
                bar=m[s].loc[ts]; mult,tick=SPEC[s]
                exitprice=None
                if side==1:
                    if bar.Low<=stop: exitprice=min(stop,bar.Open)-tick
                    elif bar.High>=target: exitprice=target-tick
                else:
                    if bar.High>=stop: exitprice=max(stop,bar.Open)+tick
                    elif bar.Low<=target: exitprice=target+tick
                if exitprice is not None:
                    pnl=(exitprice-entry)*side*mult*qty-fee*qty
                    equity+=pnl; trades.append({'Future':s,'Entrée':opened,'Sortie':ts,'Sens':side,'PnL USD':pnl,'Capital':equity}); pos=None
                continue
            if pending:
                s,side,stop=pending; pending=None
                bar=m[s].loc[ts]; mult,tick=SPEC[s]
                entry=bar.Open+side*tick
                risk=(entry-stop)*side
                if np.isfinite(risk) and risk>0:
                    qty=int(max(0,equity*.005)//(risk*mult+fee+tick*mult))
                    if not qty: diag[s]['Capital insuffisant']+=1
                    if qty:
                        diag[s]['Entrées']+=1
                        target=entry+side*2*risk
                        pos=(s,side,entry,stop,target,qty,ts)
                        # conservative same-bar stop first
                        hitstop=bar.Low<=stop if side==1 else bar.High>=stop
                        hittarget=bar.High>=target if side==1 else bar.Low<=target
                        if hitstop or hittarget:
                            price=(stop if hitstop else target)-side*tick
                            pnl=(price-entry)*side*mult*qty-fee*qty
                            equity+=pnl; trades.append({'Future':s,'Entrée':ts,'Sortie':ts,'Sens':side,'PnL USD':pnl,'Capital':equity}); pos=None
                else: diag[s]['SL invalide']+=1
                continue
            for s in SYMS:
                if s not in waiting: continue
                side,start=waiting[s]
                t=tech[s].iloc[i]
                if all(t[k]==side for k in ['state','W','D','H1']):
                    pending=(s,side,t.low if side==1 else t.high); del waiting[s]; break
        st.write('Période commune',str(p.index[0]),str(p.index[-1]))
        st.write('Alertes brutes par future',sig.ne(0).sum())
        st.subheader('Diagnostic des confirmations')
        st.caption('Confirmations manquantes et alignements comptés par bougie en attente, non par alerte unique.')
        st.dataframe(pd.DataFrame(diag).T)
        st.write('Trades clôturés',len(trades))
        if pos: st.warning('Une position ouverte en fin de période est exclue des résultats.')
        if not trades: st.info('Aucun trade clôturé avec ces conditions et ce capital.'); return
        df=pd.DataFrame(trades); pnl=df['PnL USD']; curve=pd.Series([capital]+df.Capital.tolist())
        st.metric('Performance nette USD',round(pnl.sum(),2))
        st.metric('Taux de réussite',f'{(pnl>0).mean():.1%}')
        st.metric('Profit factor',round(pnl.clip(lower=0).sum()/(-pnl.clip(upper=0).sum()),2) if (pnl<0).any() else 'Non défini')
        st.metric('Drawdown réalisé maximal',f'{(1-curve/curve.cummax()).max():.2%}')
        st.line_chart(curve); st.dataframe(df)
    except Exception as e:
        st.error(str(e))
    st.caption('Une position à la fois, priorité ES/NQ/ZT/ZN/ZB, 1 tick de slippage par côté. Pas de contrôle de marge ni de validation hors échantillon. Les résultats ne sont pas une preuve de rentabilité.')
