"""统一实验产物、GPT 加载和语料读取；不重新训练 Tokenizer。"""
import json, random, hashlib, time, shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformer_chapter.models import GPTLanguageModel
from transformer_chapter.data import ByteBPETokenizer, CausalLanguageModelingDataset, read_unlabeled_text
from transformer_chapter.training.engine import evaluate_language_model, set_seed


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(path, device='cpu'):
    # 只加载自己训练或可信来源的 checkpoint，旧格式含 Python RNG 对象。
    return torch.load(path, map_location=device, weights_only=False)


def run_dir_for(checkpoint):
    p = Path(checkpoint).resolve().parent
    return p.parent if p.name == 'checkpoints' else p


def load_gpt(checkpoint, device='cpu'):
    run = run_dir_for(checkpoint)
    ck = load_checkpoint(checkpoint)
    tokenizer = ByteBPETokenizer.load(run / 'tokenizer.json')
    cfg = ck['model_config']
    if cfg['vocab_size'] != tokenizer.vocab_size:
        raise ValueError('Tokenizer 与模型词表大小不一致')
    model = GPTLanguageModel(**cfg)
    model.load_state_dict(ck['model_state']); model.to(device).eval()
    return model, tokenizer, ck


def lm_loaders(directory, tokenizer, block_size, batch_size, seed, max_blocks=0):
    if min(block_size,batch_size) < 1 or max_blocks < 0:
        raise ValueError('非法的 batch/block 配置')
    paths = {s: Path(directory)/f'{s}.jsonl' for s in ('train','validation','test')}
    loaders = {}
    for s,p in paths.items():
        texts = [text for _,text in read_unlabeled_text(p)]
        ds = CausalLanguageModelingDataset(texts,tokenizer,block_size=block_size)
        if max_blocks:
            ds = torch.utils.data.Subset(ds,range(min(max_blocks,len(ds))))
        loaders[s] = DataLoader(ds,batch_size=batch_size,shuffle=s=='train',generator=torch.Generator().manual_seed(seed))
    return loaders,{s:fingerprint(p) for s,p in paths.items()}


def new_run(output,dataset,model):
    run = Path(output)/dataset/model/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run.mkdir(parents=True,exist_ok=False)
    return run


class Recorder:
    """逐 Epoch 原子保存；best/latest 是副本，不丢失历史。"""
    def __init__(self, run, config, tokenizer, data_hashes):
        self.run = Path(run); self.config=config; self.history=[]; self.index=[]; self.best=float('inf'); self.best_epoch=0
        tokenizer.save(self.run/'tokenizer.json')
        write_json(self.run/'experiment_config.json',config)
        write_json(self.run/'data_fingerprint.json',data_hashes)
        self.hashes=data_hashes

    def save(self, epoch, model, optimizer, train, validation, extra=None):
        import csv
        improved = validation['loss'] < self.best
        if improved: self.best=validation['loss']; self.best_epoch=epoch
        ck={'format_version':1,'epoch':epoch,'model_state':model.state_dict(),'model_config':model.model_config,
            'optimizer_state':optimizer.state_dict(),'experiment_config':self.config,'train_metrics':train,
            'validation_metrics':validation,'best_validation_loss':self.best,'rng_state':{'python':random.getstate(),
            'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        if extra: ck.update(extra)
        path=self.run/'checkpoints'/f'epoch_{epoch:04d}.pt'; path.parent.mkdir(exist_ok=True)
        temp=path.with_suffix('.tmp'); torch.save(ck,temp); temp.replace(path)
        for dest in [path.parent/'latest.pt']+([self.run/'best.pt'] if improved else []):
            temp=dest.with_suffix('.tmp'); shutil.copyfile(path,temp); temp.replace(dest)
        row={'epoch':epoch,'train':train,'validation':validation}; self.history.append(row)
        self.index.append({**row,'checkpoint':str(path.relative_to(self.run)),'is_best':improved})
        write_json(self.run/'history.json',self.history)
        write_json(self.run/'checkpoint_index.json',{'format_version':1,'task':self.config['task'],'selection_metric':'validation.loss','selection_direction':'min','epochs':self.index})
        (self.run/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.history),encoding='utf-8')
        rows=[{'epoch':r['epoch'],**{f'{s}_{k}':v for s in ('train','validation') for k,v in r[s].items() if isinstance(v,(int,float))}} for r in self.history]
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (self.run/'history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
        print(f'Epoch {epoch}: train={train} validation={validation}',flush=True)

    def finish(self, test):
        write_json(self.run/'training_report.json',{'run_id':self.run.name,'experiment_config':self.config,'best_epoch':self.best_epoch,'best_validation_loss':self.best,'test_metrics':test,'data_fingerprint':self.hashes,'checkpoint_policy':'save_every_epoch'})
        print('实验产物:',self.run,flush=True)
