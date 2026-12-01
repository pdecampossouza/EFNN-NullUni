"""Publication-inspired illustrations from actual demo state; no fabricated results."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from operators import null_uninorm,null_unineuron
from weighted_soda import WeightedSODA
from interpretability import rule_change


def make_plots(r,out):
    tr=r['trace']; t=np.array([a['t'] for a in tr]); col=lambda k: np.array([a[k] for a in tr]); names=['sensor_A','sensor_B','noise']; colors=['#2874A6','#159D90','#C58435']; snaps=r['snapshots']; phases=[snaps[0],min(snaps,key=lambda s:abs(s['t']-len(r['X'])//2)),snaps[-1]]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'figure.dpi':130})
    def shade(ax):
        if r['region']:
            a,b=r['region']; ax.axvspan(a,b,color='grey',alpha=.14) if a!=b else ax.axvline(a,color='grey',ls='--',alpha=.6)
    def save(fig,name): fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=150,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.8)); ax.plot(t,col('accuracy'),label='Evolving cumulative',color=colors[0],lw=2); ax.plot(t,col('frozen_accuracy'),label='Frozen cumulative',color=colors[2]); ax.plot(t,col('rolling_accuracy'),label='Evolving rolling (75)',color=colors[1],alpha=.75); shade(ax); ax.set(xlabel='Stream sample',ylabel='Accuracy',ylim=(0,1.02),title='Prequential classification | evolving vs frozen'); ax.legend(loc='lower left',ncol=3,fontsize=8); save(fig,'accuracy')
    fig,ax=plt.subplots(figsize=(9,3.5));
    for k,c in zip(names,colors): ax.plot(t,col(k),label=k,color=c,lw=1.8)
    shade(ax); ax.set(xlabel='Stream sample',ylabel='LOFO relevance',ylim=(-.02,1.02),title='Incremental feature relevance (cumulative class statistics)'); ax.legend(); save(fig,'feature_relevance')
    fig,ax=plt.subplots(figsize=(9,3.7)); ax.step(t,col('rules'),label='Fuzzy rules',where='post'); ax.step(t,col('planes'),label='DA planes',where='post',alpha=.7); ax.step(t,col('classes'),label='Known classes',where='post',color=colors[2]); shade(ax); ax.set(xlabel='Stream sample',ylabel='Count',title='Autonomous structural evolution'); ax.legend(); save(fig,'rule_evolution')
    fig,ax=plt.subplots(figsize=(9,3)); ax.plot(t,col('max_rule_change'),color=colors[1]); shade(ax); ax.set(xlabel='Stream sample',ylabel='Maximum change',ylim=(0,1.02),title='Degree of antecedent change | Eq. 65 (surviving focal IDs only)'); save(fig,'rule_change')
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),sharey=True); grid=np.linspace(r['X'][:,0].min()-1,r['X'][:,0].max()+1,300)
    for ax,s in zip(axs,phases):
        for rule in s['rules']: ax.plot(grid,np.exp(-.5*((grid-rule['center'][0])/rule['sigma'][0])**2),label=f"R{rule['id']}",lw=1.3,alpha=.8)
        ax.set(title=f"t={s['t']} | {len(s['rules'])} rules",xlabel='Sensor A',ylim=(0,1.05)); ax.legend(fontsize=6,ncol=2,loc='upper right') if len(s['rules'])<=10 else None
    axs[0].set_ylabel('Gaussian membership'); fig.suptitle('Evolving membership functions'); save(fig,'memberships')
    # Compare weighted vs unweighted on identical bootstrap data (actual model fits).
    X=r['X'][:r['summary']['bootstrap']]; w=snaps[0]['weights']; fig,axs=plt.subplots(1,2,figsize=(9,4),sharex=True,sharey=True)
    for ax,weighted in zip(axs,[False,True]):
        soda=WeightedSODA(r['summary']['gamma'],weighted).fit(X,w); lab=soda.labels(X); ax.scatter(X[:,0],X[:,1],c=lab,cmap='tab20',s=14,alpha=.65); ax.scatter(soda.centers[:,0],soda.centers[:,1],marker='X',s=95,c='black',edgecolors='white',linewidths=.6); ax.set(title=f"{'Weighted' if weighted else 'Unweighted'} SODA | {len(soda.ids)} clouds",xlabel='Sensor A')
    axs[0].set_ylabel('Sensor B'); fig.suptitle('Influence of feature relevance on cloud discovery'); save(fig,'soda_partition')
    # Surfaces of the published operator, not performance results.
    a=np.linspace(0,1,80); A,B=np.meshgrid(a,a); fig=plt.figure(figsize=(11,3.8))
    for i,(e,u,title) in enumerate([(0,1,'AND'),(0,0,'OR'),(.75,.35,'Interior null-uninorm')]):
        ax=fig.add_subplot(1,3,i+1,projection='3d'); z=null_uninorm(A,B,e,u); ax.plot_surface(A,B,z,cmap='viridis',linewidth=0,antialiased=True); ax.set(xlabel='a₁',ylabel='a₂',zlabel='Output',title=title,zlim=(0,1))
    save(fig,'operator_surfaces')
    idx=sorted(r['explanations'])[-1]; ex=r['explanations'][idx]['explanation']; k=int(np.argmax(ex['scores'])); contrib=ex['contributions'][:,k]; order=np.argsort(np.abs(contrib))[::-1][:12]; other=contrib.sum()-contrib[order].sum(); vals=np.r_[ex['bias'][k],contrib[order],other]; labels=['Bias']+[f'R{ex["ids"][i]}' for i in order]+['Other rules']; fig,ax=plt.subplots(figsize=(8,4)); ax.barh(labels,vals,color=np.where(vals>=0,colors[1],colors[2])); ax.axvline(0,color='black',lw=.8); ax.invert_yaxis(); ax.set(xlabel='Signed score contribution',title=f"Local explanation | t={idx}, predicted {ex['prediction']}, true {r['explanations'][idx]['true']}\nSum = {ex['scores'][k]:.4f} (not a probability)"); save(fig,'local_explanation')
    classes=sorted(set(col('true'))|set(col('pred'))); mat=np.array([[np.sum((col('true')==a)&(col('pred')==b)) for b in classes] for a in classes]); fig,ax=plt.subplots(figsize=(4.8,4)); im=ax.imshow(mat,cmap='Blues'); ax.set(xticks=range(len(classes)),yticks=range(len(classes)),xticklabels=classes,yticklabels=classes,xlabel='Predicted',ylabel='True',title='Prequential confusion matrix');
    for i in range(len(classes)):
        for j in range(len(classes)): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
    fig.colorbar(im,ax=ax); save(fig,'confusion')
    # Rule identity and semantic evolution, select longest observed lifetime.
    ids={rr['id'] for s in snaps for rr in s['rules']}; rid=max(sorted(ids),key=lambda i:sum(any(rr['id']==i for rr in s['rules']) for s in snaps)); ts=[]; vals=[]; centers=[]
    for s in snaps:
        rule=next((rr for rr in s['rules'] if rr['id']==rid),None)
        ts.append(s['t']); vals.append([rule['coefficients'][s['classes'].index(k)] if rule is not None and k in s['classes'] else np.nan for k in classes]); centers.append(rule['center'][0] if rule else np.nan)
    fig,ax=plt.subplots(figsize=(9,3.8));
    for j,k in enumerate(classes): ax.plot(ts,np.array(vals)[:,j],label=f'Class {k} coefficient')
    shade(ax); ax.set(xlabel='Stream sample (post-update)',ylabel='Coefficient',title=f'Persistent focal rule R{rid} | semantic trajectory'); ax.legend(); save(fig,'persistent_rule')
