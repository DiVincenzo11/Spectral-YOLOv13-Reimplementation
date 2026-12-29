"""Verify and summarize completed runs; never choose a seed using test scores."""
import argparse,hashlib,json,shutil,statistics,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();summary=json.loads((a.runs/'summary.json').read_text(encoding='utf-8'))
    protocol=summary['protocol'];variants=protocol['variants'];seeds=protocol['seeds']
    if len(summary['results'])!=len(variants)*len(seeds):raise ValueError('Incomplete experiment')
    a.out.mkdir(parents=True,exist_ok=True);aggregate={};curves={};records={};initial_hashes=set()
    for variant in variants:
        tests=[];histories=[];completions=[]
        for seed in seeds:
            folder=a.runs/f'{variant}-seed{seed}'
            history=json.loads((folder/'history.json').read_text());config=json.loads((folder/'config.json').read_text())
            completion=json.loads((folder/'completion.json').read_text());test=json.loads((folder/'evaluation/test.json').read_text())
            best=max(history,key=lambda h:h['validation']['map50_95'])
            digest=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()
            if len(history)!=protocol['config']['train']['epochs']:raise ValueError('Missing epochs')
            assert best['epoch']==test['selected_epoch']
            assert digest==test['checkpoint_sha256']==completion['best_checkpoint_sha256']
            assert test['manifest_sha256']==protocol['manifest_sha256']
            initial_hashes.add(config['initialization']['initial_backbone_tensor_sha256'])
            tests.append(test);histories.append(history);completions.append(completion)
            destination=a.out/f'{variant}-seed{seed}';destination.mkdir(exist_ok=True)
            for name in ['history.json','config.json','completion.json','best-validation.json']:
                shutil.copy2(folder/name,destination/name)
            for file in (folder/'evaluation').glob('*.json'):shutil.copy2(file,destination/file.name)
        aggregate[variant]={'runs':len(tests),'parameters':config['parameters'],
            'map50_mean':statistics.mean(t['map50'] for t in tests),
            'map50_std':statistics.stdev(t['map50'] for t in tests) if len(tests)>1 else 0.,
            'map50_95_mean':statistics.mean(t['map50_95'] for t in tests),
            'map50_95_std':statistics.stdev(t['map50_95'] for t in tests) if len(tests)>1 else 0.,
            'training_seconds':sum(c['seconds'] for c in completions),
            'selected_epochs':[t['selected_epoch'] for t in tests],
            'amp_overflow_skipped_steps':sum(e['amp_overflow_skipped_steps'] for h in histories for e in h)}
        curves[variant]=histories;records[variant]=tests
    assert len(initial_hashes)==1,'Compared initial backbone tensors differ'
    result={'aggregate':aggregate,'per_seed':summary['results'],'paired_initial_backbone_sha256':initial_hashes.pop(),
            'seed_std_scope':'sample standard deviation over training seeds on the SAME fixed test images; not independent test datasets or statistical significance',
            'protocol':protocol,'integrity_checks':['all runs complete','best epoch chosen by validation only','checkpoint and manifest SHA-256 match','initial backbone tensors identical']}
    (a.out/'experiment.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    colors={'native':'#557b9b','control':'#9a8b7a','spectral':'#238b72'}
    titles={'native':'Native YOLOv13n','control':'No WIO / no CP','spectral':'WIO + CP reconstruction'}
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    for variant in variants:
        values=np.array([[e['validation']['map50_95']*100 for e in h] for h in curves[variant]])
        epochs=np.arange(1,values.shape[1]+1);mean=values.mean(0);std=values.std(0,ddof=1) if len(values)>1 else mean*0
        axes[0].plot(epochs,mean,label=titles[variant],color=colors[variant]);axes[0].fill_between(epochs,mean-std,mean+std,color=colors[variant],alpha=.12)
    axes[0].set(xlabel='Epoch',ylabel='Validation COCO AP50:95 (%)',title='Validation-only checkpoint selection')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    for ax,key,title in zip(axes[1:],['map50_95','map50'],['Official mirror test: AP50:95','Official mirror test: AP50']):
        means=[100*aggregate[v][key+'_mean'] for v in variants];std=[100*aggregate[v][key+'_std'] for v in variants]
        ax.bar(range(len(variants)),means,yerr=std,capsize=4,color=[colors[v] for v in variants],alpha=.75)
        for i,variant in enumerate(variants):
            ys=[100*t[key] for t in records[variant]];xs=i+np.linspace(-.12,.12,len(ys));ax.scatter(xs,ys,s=20,color='#222222',zorder=4)
            ax.text(i,means[i]+std[i]+.4,f'{means[i]:.2f}',ha='center',fontsize=9)
        ax.set_xticks(range(len(variants)),['Native','Control','WIO + CP']);ax.set(ylabel='COCO AP (%)',title=title,ylim=(0,max(5.,max(m+s for m,s in zip(means,std))*1.25)))
    fig.suptitle(f'RF100 coral growth forms | 427 train / 93 val / 74 test | seeds {", ".join(map(str,seeds))}',fontsize=13)
    fig.text(.5,-.03,'Nano backbone, 320 px, 80 epochs; COCO backbone-only initialization. Not four-class health assessment or original paper reproduction.',ha='center',fontsize=9)
    fig.savefig(a.out/'comparison.png',dpi=160,bbox_inches='tight');plt.close(fig)
    matrix=[]
    for variant in variants:
        matrix.append([np.mean([t['per_class'][i]['ap50_95'] for t in records[variant]])*100 if records[variant][0]['per_class'][i]['ground_truth'] else np.nan for i in range(len(protocol['classes']))])
    fig,ax=plt.subplots(figsize=(14,3.5),layout='constrained')
    cmap=plt.colormaps['YlGnBu'].copy();cmap.set_bad('#dddddd');im=ax.imshow(np.ma.masked_invalid(matrix),cmap=cmap,aspect='auto',vmin=0,vmax=max(10.,float(np.nanmax(matrix)))))
    ax.set_xticks(range(len(protocol['classes'])),protocol['classes'],rotation=45,ha='right',fontsize=9)
    ax.set_yticks(range(len(variants)),[titles[v] for v in variants],fontsize=9)
    for i,row in enumerate(matrix):
        for j,value in enumerate(row):ax.text(j,i,'no GT' if np.isnan(value) else f'{value:.1f}',ha='center',va='center',fontsize=8)
    ax.set_title('Per-class test COCO AP50:95 (%) | mean over training seeds | sparse classes remain in the report')
    fig.colorbar(im,ax=ax,label='AP (%)');fig.savefig(a.out/'per-class.png',dpi=160,bbox_inches='tight');plt.close(fig)
    print(json.dumps({'aggregate':aggregate,'integrity_checks':result['integrity_checks']}),flush=True)


if __name__=='__main__':main()
