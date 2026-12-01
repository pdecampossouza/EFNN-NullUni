"""Optional Streamlit interface for the educational synthetic stream."""
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from demo import run,NAMES
from interpretability import rules_text
from weighted_soda import WeightedSODA
from operators import null_uninorm

st.set_page_config(page_title='EFNN-NullUni Playground',layout='wide')
st.title('EFNN-NullUni | Interpretability Playground')
st.caption('Souza & Lughofer · Fuzzy Sets and Systems (2022) · Educational Python reconstruction')
st.markdown('[Read the paper](https://doi.org/10.1016/j.fss.2022.01.010) — Synthetic data; not the original benchmark.')
with st.sidebar.form('settings'):
    n=st.slider('Samples',200,1500,900,100); gamma=st.slider('SODA granularity γ',2,7,6); psi=st.slider('RWLS forgetting factor',.95,1.,.99,.01); drift=st.selectbox('Concept drift',['gradual','abrupt','recurring','static']); weighted=st.checkbox('Weighted SODA geometry',True); multi=st.checkbox('Introduce new class online',False); mode=st.selectbox('Connectives',['alternating','AND','OR']); seed=st.number_input('Seed',min_value=0,value=42,step=1); go=st.form_submit_button('Run stream')
if go or 'experiment' not in st.session_state:
    with st.spinner('Processing synthetic observations in test-then-train order...'):
        st.session_state.experiment=run(n,int(seed),drift,gamma,psi,multi,weighted,mode)
r=st.session_state.experiment; s=r['summary']; df=pd.DataFrame(r['trace']).set_index('t'); snaps=r['snapshots']
a,b,c,d=st.columns(4); a.metric('Prequential accuracy',f'{s["accuracy"]:.1%}'); b.metric('Frozen accuracy',f'{s["frozen_accuracy"]:.1%}'); c.metric('Final rules',s['final_rules']); d.metric('Known classes',s['final_classes'])
st.caption(f"Run: γ={s['gamma']}, ψ={s['forgetting']}, seed={s['seed']}; {s['drift']} drift; weighted geometry={s['weighted_soda']}")
tabs=st.tabs(['Performance','Weighted SODA','Feature relevance','Rule evolution','Memberships','Local explanations','Fuzzy operator'])
with tabs[0]:
    st.line_chart(df[['accuracy','frozen_accuracy','rolling_accuracy']]); st.dataframe(pd.crosstab(df['true'],df['pred'],rownames=['True'],colnames=['Predicted'])); st.download_button('Download prequential trace',df.to_csv(),'history.csv')
with tabs[1]:
    X=r['X'][:s['bootstrap']]; w=snaps[0]['weights']; fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,enabled in zip(axs,[False,True]):
        model=WeightedSODA(s['gamma'],enabled).fit(X,w); ax.scatter(X[:,0],X[:,1],c=model.labels(X),cmap='tab20',s=14); ax.scatter(model.centers[:,0],model.centers[:,1],marker='X',c='black',s=90); ax.set(title=f"{'Weighted' if enabled else 'Unweighted'}: {len(model.ids)} clouds",xlabel='Sensor A',ylabel='Sensor B')
    st.pyplot(fig); plt.close(fig); st.caption('Both fits use identical bootstrap observations and granularity.')
with tabs[2]:
    st.line_chart(df[NAMES]); st.caption('LOFO uses cumulative class covariance statistics. A relevance score is not a causal effect.')
with tabs[3]:
    st.line_chart(df[['rules','planes','classes']]); st.line_chart(df[['max_rule_change']]); st.dataframe(pd.DataFrame(r['events'],columns=['t','event','id'])); i=st.slider('Rule snapshot',0,len(snaps)-1,len(snaps)-1); snap=snaps[i]; threshold=st.slider('Display relevance threshold',0.,1.,.8,.05); st.caption(f"Post-update snapshot t={snap['t']}; threshold only hides terms in the text."); st.code(rules_text(snap,NAMES,threshold),language='text')
with tabs[4]:
    i=st.slider('Membership snapshot',0,len(snaps)-1,len(snaps)-1); j=NAMES.index(st.selectbox('Feature',NAMES)); snap=snaps[i]; grid=np.linspace(r['X'][:,j].min()-1,r['X'][:,j].max()+1,250); fig,ax=plt.subplots(figsize=(9,4));
    for rule in snap['rules']: ax.plot(grid,np.exp(-.5*((grid-rule['center'][j])/rule['sigma'][j])**2),label=f"R{rule['id']}")
    ax.set(xlabel=NAMES[j],ylabel='Membership',title=f"t={snap['t']}"); ax.legend(ncol=3,fontsize=8); st.pyplot(fig); plt.close(fig)
with tabs[5]:
    t=st.selectbox('Pre-update example',sorted(r['explanations'])); record=r['explanations'][t]; e=record['explanation']; k=int(np.argmax(e['scores'])); st.write(f"True class: {record['true']} | Predicted class: {e['prediction']} | Score: {e['scores'][k]:.4f}"); st.bar_chart(pd.Series(np.r_[e['bias'][k],e['contributions'][:,k]],index=['Bias']+[f'R{i}' for i in e['ids']],name='Signed contribution')); st.caption('The bias and all rule contributions sum to the emitted score; no calibrated probabilities.')
with tabs[6]:
    choice=st.selectbox('Operator',['AND','OR','Interior']); e,u={'AND':(0,1),'OR':(0,0),'Interior':(.75,.35)}[choice]; grid=np.linspace(0,1,100); a,b=np.meshgrid(grid,grid); fig,ax=plt.subplots(figsize=(5,4)); im=ax.contourf(a,b,null_uninorm(a,b,e,u),levels=np.linspace(0,1,21),cmap='viridis'); fig.colorbar(im,ax=ax); ax.set(xlabel='a1',ylabel='a2',title=f'Null-uninorm (e={e}, u={u})'); st.pyplot(fig); plt.close(fig)
