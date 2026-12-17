"""Generate editable-by-code vector figures and notebook previews."""
from experiment import ROOT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

blue, teal, red, pale, ink='#275D92','#00796E','#B34623','#DCEFEA','#172F45'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':ink,
    'axes.labelcolor':ink,'axes.titlecolor':ink,'axes.titleweight':'bold',
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A6B7BE',
    'axes.axisbelow':True,'axes.linewidth':.6,'xtick.color':ink,'ytick.color':ink,
    'xtick.major.size':2,'ytick.major.size':2,'lines.linewidth':1.9,
    'legend.frameon':False,'legend.fontsize':8.4,'pdf.fonttype':42})

def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(ROOT/'figures'/f'{name}.{ext}',dpi=172)
    plt.close(fig)

def base(w=6.4,h=2.62):
    fig,ax=plt.subplots(figsize=(w,h))
    ax.grid(axis='y',color='#DDE4E7',lw=.6)
    fig.subplots_adjust(left=.1,bottom=.2,right=.967,top=.81)
    return fig,ax

def percent(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))

def generate():
    (ROOT/'figures').mkdir(exist_ok=True)
    s=pd.read_csv(ROOT/'results/summary.csv')
    day=pd.read_csv(ROOT/'results/day.csv')
    d=s.query("dataset=='independent' and alpha==0.1 and K==1")
    fig,ax=base()
    for key,col,lab,m in [('Bonferroni',blue,'Бонферрони','^'),('JANET',teal,'JANET','o'),('Point',red,'Поточечно','s')]:
        t=d[d.method==key]
        ax.plot(t.H,t.joint,'-'+m,color=col,label=lab,markersize=4)
    ax.axhline(.9,ls=':',lw=1,color=ink)
    ax.set(ylim=(.15,1.01),xticks=[6,12,18,24],yticks=[.2,.4,.6,.8,.9,1],xlabel='Горизонт прогноза H')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.025),ncol=3)
    percent(ax)
    save(fig,'horizon')
    fig,axs=plt.subplots(1,2,figsize=(6.55,2.52))
    fig.subplots_adjust(left=.078,right=.98,top=.81,bottom=.20,wspace=.31)
    t=s.query("dataset=='independent' and alpha==.1 and H==24 and method=='JANET'")
    for ax in axs:
        ax.grid(axis='y',color='#DDE4E7',lw=.6)
        ax.set(xticks=[1,2,3],xlabel='Допуск K',xlim=(.65,3.35))
    a,b=axs
    a.plot(t.K,t.coverage,'o-',c=teal,label='Меньше K промахов',zorder=3)
    a.plot(t.K,t.joint,'s--',c=red,label='Без промахов',ms=4)
    a.set(ylim=(.5,1.02),yticks=[.5,.6,.7,.8,.9,1])
    a.legend(loc='lower left',bbox_to_anchor=(-.05,.01),fontsize=8)
    percent(a)
    a.set_title('Доля траекторий',fontsize=10,loc='left',pad=8)
    b.bar(t.K,t.width,color=blue,width=.53)
    b.set(ylim=(0,13.3),yticks=[0,3,6,9,12])
    b.set_title('Средняя ширина',fontsize=10,loc='left',pad=8)
    for k,v in zip(t.K,t.width):
        b.text(k,v+.35,f'{v:.2f}'.replace('.',','),ha='center',fontsize=9)
    save(fig,'tolerance')
    fig,ax=base(6.6,2.9)
    for k,col,lab in [(1,'#C6DAEB','K = 1'),(3,'#7CC5B6','K = 3')]:
        ax.fill_between(day.hour,day[f'lo{k}'],day[f'hi{k}'],color=col,label=lab)
    ax.plot(day.hour,day.pred,c=ink,ls='--',label='Прогноз',lw=1.45)
    ax.plot(day.hour,day.truth,'o-',c=teal,label='Факт',ms=4)
    u=day[day.miss3]
    ax.scatter(u.hour,u.truth,color=red,zorder=6,s=37,label='Промах при K = 3')
    ax.set(xticks=day.hour,xlim=(11.65,23.35),ylim=(-50,2010),yticks=[0,500,1000,1500,2000],xlabel='Час суток')
    ax.legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,1.02),columnspacing=.98,handlelength=1.5)
    save(fig,'day')
    fig,ax=base(6.55,2.42)
    ax.set(xticks=day.hour,xlim=(11.5,23.5),ylim=(0,4.7),xlabel='Час суток')
    ax.bar(day.hour,day.z,width=.52,color=[red if b else blue for b in day.miss3])
    for k,c,st in [(1,ink,'-'),(2,teal,'--'),(3,red,':')]:
        q=day[f'q{k}'][0]
        ax.axhline(q,c=c,ls=st,label=f'K = {k}     q = {q:.3f}'.replace('.',','),lw=1.5)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    save(fig,'scores')
    fig,ax=base(6.3,2.4)
    t=s.query("dataset=='independent' and alpha==.1 and K==1 and method=='JANET'")
    a=np.arange(1,25)
    ax.bar(a,.9**a,color=blue,width=.73)
    ax.plot(a,[.9]*24,ls='--',color=teal,label='Один шаг')
    ax.plot([24],[.9**24],'o',c=red,ms=5)
    ax.text(22.7,.16,'7,98%',ha='right',c=red,weight='bold')
    ax.text(2,.76,'90% на каждом шаге',color=teal,va='top',ha='left',bbox=dict(facecolor='white',edgecolor='none',pad=1.7))
    ax.set(xticks=[1,6,12,18,24],ylim=(0,1.02),xlim=(.25,24.75),xlabel='Число независимых попаданий, требуемых одновременно')
    fig.subplots_adjust(top=.96,bottom=.22)
    percent(ax)
    save(fig,'intuition')
if __name__=='__main__': generate()
