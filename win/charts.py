import os
os.environ['MPLBACKEND']='Agg'
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as mt
from pathlib import Path
from runtime import ROOT
from experiment import EXPERIMENTS
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
def graph(root,filename):
    traces={}
    for name in EXPERIMENTS:
        items=EventAccumulator(str(root/name),size_guidance={'scalars':0}).Reload().Scalars('Training/mean_reward')
        traces[name]=np.array([(p.step,p.value) for p in items]).T
    mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#122D46','xtick.color':'#556D81','ytick.color':'#556D81','font.size':11})
    fig,axes=plt.subplots(2,2,figsize=(13.1,7.7),dpi=140)
    fig.subplots_adjust(left=.07,right=.97,top=.794,bottom=.115,wspace=.16,hspace=.55)
    fig.text(.028,.924,'Как менялась средняя награда за эпизод',weight='bold',size=22)
    fig.text(.029,.87,'Тонкая линия показывает значения TensorBoard, толстая — среднее за 25 последних итераций.',size=12,color='#435F75')
    names=list(traces)
    for k,(ax,caption,ids,color) in enumerate(zip(axes.flat,
        ['Исходная модель и короткий запуск','Усиление награды за доставку','Усиление награды за исходную позу','Без награды за приближение к кубу'],
        [[0,1],[0,2],[0,3],[0,4]],['#8152B8','#00866F','#B05314','#BF3D52'])):
        ax.set_title(caption,loc='left',size=13,weight='bold',pad=10)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',color='#DDE6EB',linewidth=.75)
        ax.set_axisbelow(True)
        ax.set_xlim(0,1010)
        ax.xaxis.set_major_locator(mt.MultipleLocator(200))
        ax.yaxis.set_major_locator(mt.MaxNLocator(5))
        for j in ids:
            x,y=traces[names[j]]
            c='#375775' if j==0 else color
            ax.plot(x,y,color=c,lw=.82,alpha=.27)
            line=np.convolve(y,np.ones(25)/25,mode='valid')
            ax.plot(x[24:],line,lw=2.2,ls='--' if j==1 else '-',color=c,label=names[j])
            ax.scatter(x[-1],y[-1],s=28,c=c,zorder=6)
        ax.set_ylim(bottom=0,top=ax.get_ylim()[1]*1.17)
        ax.legend(loc='upper left',ncol=2,frameon=False,handlelength=2,fontsize=10,borderaxespad=.12)
    fig.text(.07,.025,'По горизонтали — индекс итерации с нуля. Масштаб награды меняется вместе с её весами.',size=11,color='#435F75')
    fig.savefig(filename,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    graph(ROOT/"logs", ROOT/"rewards.png")
