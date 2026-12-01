import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from itertools import combinations
st.set_page_config(page_title='NJOASOA Intermarket',layout='wide')
st.title('NJOASOA Intermarket Futures')
tf=st.selectbox('Unité de temps',['M15','H1','H4','Daily'],index=1)
n=st.slider('Fenêtre statistique (bougies)',30,120,60)
if st.button('Actualiser'): st.cache_data.clear()
@st.cache_data(ttl=300)
def load(tf):
    interval,period={'M15':('15m','60d'),'H1':('1h','730d'),'H4':('1h','730d'),'Daily':('1d','2y')}[tf]
    out={}
    for s in ['ES','NQ','ZT','ZN','ZB']:
        try:
            d=yf.Ticker(s+'=F').history(period=period,interval=interval,auto_adjust=False)
            if not d.empty:
                x=d.Close.dropna(); x.index=pd.to_datetime(x.index,utc=True)
                if tf=='H4': x=x.resample('4h').last().dropna()
                if tf!='Daily': x=x[x.index+pd.Timedelta({'M15':'15min','H1':'1h','H4':'4h'}[tf])<=pd.Timestamp.now(tz='UTC')]
                else: x=x[x.index.date<pd.Timestamp.now(tz='America/Chicago').date()]
                out[s]=x
        except Exception: pass
    return pd.DataFrame(out)
p=load(tf)
st.caption('Yahoo Finance • Cache 5 min • Cotations potentiellement différées • H4 ancré en UTC')
if len(p.columns)!=5:
    st.error('Couverture incomplète : '+', '.join(p.columns)+'. Aucun signal global.'); st.stop()
st.write('Dernières observations UTC',pd.DataFrame({'Date':{c:p[c].last_valid_index() for c in p}}))
p=p.dropna(); r=np.log(p).diff().dropna()
if len(r)<2*n+2: st.error('Historique commun insuffisant'); st.stop()
st.line_chart(p.tail(n).div(p.tail(n).iloc[0]).mul(100))
st.subheader('Corrélations des rendements'); st.dataframe(r.tail(n).corr().round(2))
rows=[]
for a,b in combinations(r.columns,2):
    hist=r.iloc[-n-1:-1]; rho=hist[a].corr(hist[b]); beta=hist[a].cov(hist[b])/hist[a].var() if hist[a].var()>0 else np.nan
    residual=hist[b]-beta*hist[a]; sd=residual.std(); z=(r[b].iloc[-1]-beta*r[a].iloc[-1]-residual.mean())/sd if sd>0 else np.nan
    ab=hist[a].shift(1).corr(hist[b]); ba=hist[b].shift(1).corr(hist[a]); leader=a if abs(ab)>abs(ba) else b
    rows.append({'Relation':a+'/'+b,'Corr.':rho,'Écart résiduel σ':z,'Corr. retard A→B':ab,'Corr. retard B→A':ba,'Leader exploratoire':leader if max(abs(ab),abs(ba))>=.3 and abs(abs(ab)-abs(ba))>=.1 else 'Indéterminé','Divergence': 'À examiner' if abs(rho)>=.6 and abs(z)>=2 else '—'})
st.subheader('Divergences et décalages'); st.dataframe(pd.DataFrame(rows).round(2),hide_index=True)
st.info('Seuils exploratoires non backtestés. Un écart résiduel ne prouve pas un retard ni un rattrapage. Aucun ordre ni signal BUY/SELL validé. Les changements de contrat peuvent fausser les résultats.')
st.caption('Dernière bougie commune : '+str(p.index[-1]))
