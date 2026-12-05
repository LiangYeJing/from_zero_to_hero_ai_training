"""05：发现历史实验、比较学习曲线、重放 checkpoint。不同任务的 loss 不可混排。"""
import argparse, csv, random, math
from pathlib import Path
from functools import partial
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from . import ROOT, DATA
from .common import read_json, write_json, load_checkpoint, load_gpt, run_dir_for, fingerprint


def optional_json(path):
    return read_json(path) if path.is_file() else {}


def scan(root):
    rows=[]
    for history in sorted(Path(root).glob('0[23467]_*/artifacts/**/history.json')):
        run=history.parent; report=optional_json(run/'training_report.json'); config=optional_json(run/'experiment_config.json') or report.get('experiment_config') or report.get('config') or report
        idx=optional_json(run/'checkpoint_index.json'); task=config.get('task') or idx.get('task') or ('image_classification' if run.parts[-3]=='cifar10' else 'classification')
        history_rows=read_json(history)
        if not history_rows: continue
        best_epoch=report.get('best_epoch',min(history_rows,key=lambda x:x['validation']['loss'])['epoch'])
        for row in history_rows:
            checkpoint=run/'checkpoints'/f"epoch_{row['epoch']:04d}.pt"
            rows.append({'run':str(run),'dataset':config.get('dataset',run.parts[-3]),'model':config.get('model',run.parts[-2]),'task':task,'epoch':row['epoch'],'checkpoint_exists':checkpoint.is_file(),'selected':row['epoch']==best_epoch,**{f'{s}_{k}':v for s in ('train','validation') for k,v in row[s].items() if isinstance(v,(int,float))}})
    return rows


def csv_save(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def verify(path, expected):
    if expected and fingerprint(path)!=expected: raise ValueError(f'数据指纹不一致：{path}')
    if not expected: print(f'警告：历史实验没有记录 {path.name} 的指纹，无法证明同一版本。')


def replay(checkpoint,data_dir,asset_dir,split,batch_size,device,legacy_max_length=None,legacy_ratio=None):
    run=run_dir_for(checkpoint); ck=load_checkpoint(checkpoint); state=ck['model_state']; report=optional_json(run/'training_report.json'); cfg=optional_json(run/'experiment_config.json') or ck.get('experiment_config') or ck.get('config') or report.get('config') or report
    hashes=optional_json(run/'data_fingerprint.json') or report.get('data_sha256',{}); model_name=cfg.get('model',run.parent.name); task=cfg.get('task',ck.get('task','')); data=Path(data_dir); eval_path=data/f'{split}.jsonl'
    if task in ('causal_language_modeling','continuation_rl') or model_name in ('gpt','decoder_only_gpt','draft_gpt','reinforce'):
        from transformer_chapter.data import CausalLanguageModelingDataset,read_unlabeled_text
        from transformer_chapter.training.engine import evaluate_language_model
        model,tok,_=load_gpt(checkpoint,device); verify(eval_path,hashes.get(split)); block=cfg.get('block_size',model.block_size)
        if task=='continuation_rl': block=cfg['prompt_tokens']+cfg['response_tokens']
        ds=CausalLanguageModelingDataset([t for _,t in read_unlabeled_text(eval_path)],tok,block_size=block)
        if cfg.get('max_blocks'): ds=Subset(ds,range(min(cfg['max_blocks'],len(ds))))
        loader=DataLoader(ds,batch_size=batch_size)
        result=evaluate_language_model(model,loader,device=device)
        if task=='continuation_rl':
            # 重放相同的贪心奖励；不重新加载外部参考模型，因此不报告 KL。
            from .rl import rollout
            rewards=[]
            with torch.no_grad():
                for x,y in loader:
                    x,y=x.to(device),y.to(device); n=cfg['prompt_tokens']; target=y[:,n-1:n-1+cfg['response_tokens']]
                    reward,_,_=rollout(model,model,x[:,:n],target,sample=False); rewards.extend(reward.tolist())
            result['ce']=result.pop('loss'); result['reward']=sum(rewards)/len(rewards); result['loss']=1-result['reward']
        return result
    if model_name=='transformer_encoder':
        from transformer_chapter.data import ByteBPETokenizer,TextClassificationDataset,collate_classification,read_labeled_text
        from transformer_chapter.data.split import baseline_random_split,stratified_split
        from transformer_chapter.models import TransformerEncoderClassifier
        from transformer_chapter.training.engine import evaluate_classifier
        path=data/('train.jsonl' if split=='validation' else 'test.jsonl'); verify(path,hashes.get(path.stem+'_jsonl_sha256'))
        rows=read_labeled_text(path); mapping=cfg['label_to_id']; rows=[(t,mapping[l]) for _,t,l in rows]
        if split=='validation':
            fn=baseline_random_split if cfg.get('validation_split','baseline_random')=='baseline_random' else stratified_split; _,idx=fn([l for _,l in rows],validation_ratio=cfg['validation_ratio'],seed=cfg['seed']); rows=[rows[i] for i in idx]
        tok=ByteBPETokenizer.load(run/'tokenizer.json'); model=TransformerEncoderClassifier(**ck['model_config']); model.load_state_dict(state)
        ds=TextClassificationDataset(rows,tok,max_length=model.model_config['max_length']); return evaluate_classifier(model,DataLoader(ds,batch_size=batch_size,collate_fn=partial(collate_classification,pad_id=tok.PAD_ID)),device=device,num_classes=len(mapping))
    if model_name in ('lenet','small_cnn','vit'):
        from cnn_chapter.data.chapter01_images import Chapter01ImageDataset,load_image_records,dataset_fingerprint
        from cnn_chapter.data.split import stratified_split
        from cnn_chapter.data.transforms import build_transforms
        from cnn_chapter.models import LeNet,SmallCNN
        from cnn_chapter.training.engine import evaluate
        path=data/('train.jsonl' if split=='validation' else 'test.jsonl'); expected=hashes.get(path.stem)
        if expected and dataset_fingerprint(path,asset_dir)!=expected: raise ValueError('图像数据内容指纹不同')
        records=load_image_records(path); ds=Chapter01ImageDataset(records,asset_root=asset_dir,transform=build_transforms(training=False))
        if split=='validation': _,idx=stratified_split(records,validation_ratio=cfg['validation_ratio'],seed=cfg['seed']); ds=Subset(ds,idx)
        if model_name=='vit':
            from transformer_chapter.models.vit import VisionTransformer
            model=VisionTransformer(cfg['num_classes'])
        else: model=(LeNet if model_name=='lenet' else SmallCNN)(cfg['num_classes'])
        model.load_state_dict(state); return evaluate(model,DataLoader(ds,batch_size=batch_size),device=device,num_classes=cfg['num_classes'])
    from classical_nn.data.chapter01_reader import read_processed_jsonl,text_rows,time_series_rows
    from classical_nn.data.sequence import CharacterVocabulary, TextClassificationDataset,pad_text_batch,SlidingWindowDataset
    from classical_nn.models.recurrent import RecurrentClassifier,RecurrentRegressor,MLPRegressor
    from classical_nn.training.engine import evaluate
    if (run/'vocabulary.json').is_file():
        path=data/('train.jsonl' if split=='validation' else 'test.jsonl'); verify(path,hashes.get(path.stem)); rows=text_rows(read_processed_jsonl(path,expected_modality='text'))
        vocab=CharacterVocabulary(read_json(run/'vocabulary.json')[2:]); mapping={int(k):v for k,v in report.get('label_mapping',cfg.get('label_mapping',{})).items()}; rows=[(t,mapping[l]) for t,l in rows]
        ratio=cfg.get('validation_ratio',legacy_ratio); max_len=cfg.get('max_length',legacy_max_length)
        if max_len is None or (split=='validation' and ratio is None): raise ValueError('旧版第二章未记录配置，请显式提供 --legacy-max-length 和 --legacy-ratio')
        if split=='validation':
            idx=list(range(len(rows))); random.Random(cfg.get('seed',42)).shuffle(idx); rows=[rows[i] for i in idx[:max(1,int(len(idx)*ratio))]]
        model=RecurrentClassifier(len(vocab),len(mapping),cell=model_name,embedding_dim=state['embedding.weight'].shape[1],hidden_size=state['output.weight'].shape[1]); model.load_state_dict(state)
        ds=TextClassificationDataset(rows,vocab,max_length=max_len); return evaluate(model,DataLoader(ds,batch_size=batch_size,collate_fn=pad_text_batch),device=device,task='classification')
    if (run/'preprocessing_report.json').is_file():
        from classical_nn.data.preprocessing import ForwardFillMedianImputer,StandardScaler
        pre=read_json(run/'preprocessing_report.json'); verify(eval_path,pre['data_sha256'].get(split)); names,rows=time_series_rows(read_processed_jsonl(eval_path,expected_modality='timeseries'),features=pre['feature_names']); imp=ForwardFillMedianImputer(np.asarray(pre['missing_value_handling']['train_medians']),names); values,mask=imp.transform(rows); scaler=StandardScaler(np.asarray(pre['scaling']['mean']),np.asarray(pre['scaling']['std'])); ds=SlidingWindowDataset(scaler.transform(values),window_size=pre['window_size'],horizon=pre['horizon'],target_valid_mask=mask)
        n=len(names)
        if model_name=='mlp':
            hidden=tuple(v.shape[0] for k,v in state.items() if k.startswith('network.') and k.endswith('.weight'))[:-1]; model=MLPRegressor(pre['window_size']*n,n,hidden_sizes=hidden)
        else:
            layers=sum(k.startswith('encoder.weight_hh_l') for k in state); model=RecurrentRegressor(n,n,cell=model_name,hidden_size=state['output.weight'].shape[1],num_layers=layers)
        model.load_state_dict(state); return evaluate(model,DataLoader(ds,batch_size=batch_size),device=device)
    raise ValueError(f'不支持的实验契约：{run}')


def plot_histories(rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups={}
    for r in rows: groups.setdefault(r['run'],[]).append(r)
    for i,(run,group) in enumerate(groups.items()):
        group=sorted(group,key=lambda r:r['epoch']); fig,ax=plt.subplots(); x=[r['epoch'] for r in group]; ax.plot(x,[r['train_loss'] for r in group],label='train'); ax.plot(x,[r['validation_loss'] for r in group],label='validation'); ax.set(xlabel='Epoch',ylabel='Recorded loss',title=f"{group[0]['dataset']} / {group[0]['model']} / {Path(run).name}"); ax.legend(); fig.tight_layout(); fig.savefig(Path(output)/f'run_{i:04d}.png'); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True); s=sub.add_parser('scan'); s.add_argument('--root',default=str(ROOT)); s.add_argument('--output',default=str(ROOT/'05_evaluation/artifacts/summary')); s.add_argument('--plot',action='store_true'); r=sub.add_parser('replay'); r.add_argument('--run',required=True); r.add_argument('--data-dir'); r.add_argument('--asset-dir',default=str(DATA.parent/'assets')); r.add_argument('--split',choices=['validation','test'],default='validation'); r.add_argument('--epoch',default='all'); r.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); r.add_argument('--batch-size',type=int,default=32); r.add_argument('--legacy-max-length',type=int); r.add_argument('--legacy-ratio',type=float); r.add_argument('--output',default=str(ROOT/'05_evaluation/artifacts/replay')); a=p.parse_args()
    if a.command=='scan':
        rows=scan(a.root); csv_save(Path(a.output)/'epochs.csv',rows); write_json(Path(a.output)/'epochs.json',rows)
        if a.plot: plot_histories(rows,a.output)
        print(f'{len(rows)} epoch records; {len(set(r["run"] for r in rows))} runs: {a.output}'); return
    run=Path(a.run).resolve(); data=a.data_dir or str(DATA/run.parts[-3]); paths=sorted((run/'checkpoints').glob('epoch_*.pt')) if a.epoch=='all' else [run/'best.pt' if a.epoch=='best' else run/'checkpoints'/f'epoch_{int(a.epoch):04d}.pt']; rows=[]
    if not paths: p.error('没有 epoch checkpoints')
    if a.split=='test' and a.epoch!='best': print('警告：逐 Epoch Test 仅用于事后诊断，不得用来选择模型。')
    for path in paths:
        metrics=replay(path,data,a.asset_dir,a.split,a.batch_size,a.device,a.legacy_max_length,a.legacy_ratio); rows.append({'checkpoint':str(path),'split':a.split,**metrics}); print(path.name,metrics)
    # 每次重评估独立保存，避免覆盖旧结果。
    from .common import new_run
    out=new_run(a.output,run.parts[-3],run.parts[-2]); write_json(out/'metrics.json',rows); csv_save(out/'metrics.csv',[{k:v for k,v in row.items() if not isinstance(v,(list,dict))} for row in rows])
if __name__=='__main__': main()
