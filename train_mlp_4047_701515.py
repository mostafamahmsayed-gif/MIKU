from pathlib import Path
import hashlib
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path.cwd()
FEATURES = ROOT / 'features_4047_701515'
RESULTS = ROOT / 'results/mlp_4047_701515'
MODELS = ROOT / 'models/classifiers/mlp_4047_701515'
ACCENTS = ['american', 'australian', 'british']
MAPPING = dict(zip(ACCENTS, range(3)))
CLASSES = [0, 1, 2]
SEEDS = [42, 123, 2026]
CONFIGS = {
    'A': dict(hidden=[128, 64], dropout=[.3, .2], weight_decay=.001, au_weight=1.0),
    'B': dict(hidden=[64, 32], dropout=[.4, .3], weight_decay=.005, au_weight=1.0),
    'C': dict(hidden=[256, 128], dropout=[.4, .3], weight_decay=.005, au_weight=1.0),
    'D': dict(hidden=[128, 64], dropout=[.3, .2], weight_decay=.001, au_weight=1.5),
}
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 10
LR = .001


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, data):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


class AccentMLP(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(192, hidden[0]), nn.ReLU(), nn.Dropout(dropout[0]),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Dropout(dropout[1]),
            nn.Linear(hidden[1], 3))

    def forward(self, x):
        return self.network(x)


def weights_for(y, speakers, au_weight):
    tab = pd.DataFrame({'y': y, 'speaker': speakers})
    assert tab.groupby('speaker').y.nunique().max() == 1
    sizes = tab.groupby('speaker').size().to_dict()
    counts = tab.groupby('y').speaker.nunique().to_dict()
    alpha = [1., au_weight, 1.]
    w = np.array([alpha[int(c)] / (counts[int(c)] * sizes[s]) for c, s in zip(y, speakers)], dtype=np.float64)
    w /= w.mean()
    assert np.isfinite(w).all() and (w > 0).all()
    totals = np.array([w[y == c].sum() for c in CLASSES])
    assert np.allclose(totals / totals[0], alpha)
    return w.astype(np.float32), totals.tolist()


def evaluate(model, x, y):
    model.eval()
    with torch.inference_mode():
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y).item()
        probs = torch.softmax(logits, dim=1).numpy()
    assert np.isfinite(probs).all()
    pred = probs.argmax(axis=1)
    truth = y.numpy()
    recalls = recall_score(truth, pred, labels=CLASSES, average=None, zero_division=0)
    return dict(accuracy=float(accuracy_score(truth, pred)),
                macro_f1=float(f1_score(truth, pred, labels=CLASSES, average='macro', zero_division=0)),
                loss=float(loss), american_recall=float(recalls[0]),
                australian_recall=float(recalls[1]), british_recall=float(recalls[2]),
                minimum_recall=float(recalls.min())), pred, probs


def plot_history(history, best_epoch, directory):
    for filename, cols, ylabel in [
        ('accuracy_curve.png', ['training_accuracy', 'validation_accuracy'], 'Accuracy (%)'),
        ('accent_recall_curve.png', [a+'_recall' for a in ACCENTS], 'Validation recall (%)'),
        ('loss_curve.png', ['training_loss', 'validation_loss'], 'Unweighted cross-entropy')]:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        for col in cols:
            scale = 1 if 'loss' in col else 100
            ax.plot(history.epoch, history[col]*scale, label=col.replace('_', ' '))
        ax.axvline(best_epoch, linestyle='--', label='Selected epoch')
        ax.set(xlabel='Epoch', ylabel=ylabel)
        if 'loss' not in filename:
            ax.set_ylim(0, 100)
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=300)
        plt.close(fig)


def main():
    start = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    print('='*65, '\nMIKU - MLP TRAINING 4047 70/15/15\n'+'='*65, sep='')
    report = read_json(ROOT / 'results/split_4047_701515_report.json')
    classical = read_json(ROOT / 'results/classical_4047_701515/classical_training_report.json')
    assert report['status'] == classical['status'] == 'PASS'
    assert not report['test_evaluated'] and not classical['test_evaluated']
    assert report['embedding_shape'] == [4047,192]
    assert report['encoder_fine_tuned'] is False and report['embedding_normalization'] is False
    assert report['test_is_retrospective'] is True and classical['test_is_retrospective'] is True
    assert classical['training_recordings']==2833 and classical['validation_recordings']==607
    hashes = {FEATURES / name: h for name,h in report['output_file_hashes'].items()}
    for p,h in hashes.items():
        assert sha(p) == h, p
    assert read_json(FEATURES/'label_mapping.json') == MAPPING
    X = np.load(FEATURES/'embeddings.npy', allow_pickle=False)
    y = np.load(FEATURES/'labels.npy', allow_pickle=False)
    speakers = np.load(FEATURES/'speaker_ids.npy', allow_pickle=False).astype(str)
    splits = np.load(FEATURES/'splits.npy', allow_pickle=False).astype(str)
    m = pd.read_csv(FEATURES/'embedding_manifest.csv', dtype=str, keep_default_na=False)
    assert X.shape == (4047,192) and X.dtype == np.float32 and np.isfinite(X).all()
    assert m.embedding_index.astype(int).tolist() == list(range(4047))
    assert np.array_equal(y, m.accent.map(MAPPING).to_numpy())
    assert np.array_equal(speakers, m.source_client_id.to_numpy(dtype=str))
    assert np.array_equal(splits, m.split.to_numpy(dtype=str))
    tr, va, te = [splits == s for s in ('train','validation','test')]
    assert [int(z.sum()) for z in (tr,va,te)] == [2833,607,607]
    assert np.bincount(y[tr], minlength=3).tolist() == [595,1644,594]
    assert np.bincount(y[va], minlength=3).tolist() == [202,202,203]
    assert np.bincount(y[te], minlength=3).tolist() == [202,202,203]
    assert m.source_clip.is_unique and m.wav_sha256.is_unique
    groups = [set(speakers[z]) for z in (tr,va,te)]
    assert list(map(len,groups)) == [1370,330,369]
    assert all(groups[i].isdisjoint(groups[j]) for i,j in [(0,1),(0,2),(1,2)])
    print('Feature integrity and alignment: PASS')
    print('Speaker ID leakage: 0')
    print('Training: 2833 | Validation: 607 | Test: 607 reserved')
    print('Test prediction and evaluation: DISABLED')
    scaler = StandardScaler().fit(X[tr])
    xt = torch.from_numpy(scaler.transform(X[tr]).astype(np.float32))
    xv = torch.from_numpy(scaler.transform(X[va]).astype(np.float32))
    yt = torch.from_numpy(y[tr].astype(np.int64))
    yv = torch.from_numpy(y[va].astype(np.int64))
    print('Training-only scaler: PASS')
    vm = m.loc[va, ['source_clip','audio_path','accent','source_client_id','wav_sha256','previous_split']].copy().reset_index(drop=True)
    old = vm.previous_split.to_numpy() == 'validation'
    added = vm.previous_split.to_numpy() == 'train'
    assert old.sum()==133 and added.sum()==474 and np.all(old | added)
    summaries = []
    for key,cfg in CONFIGS.items():
        weights, totals = weights_for(y[tr], speakers[tr], cfg['au_weight'])
        print(f'\nCONFIG {key} | Class totals: {np.round(totals, 3)}', flush=True)
        for seed in SEEDS:
            run_start = time.perf_counter()
            run = f'mlp_{key.lower()}_seed_{seed}'
            rd, md = RESULTS/run, MODELS/run
            rd.mkdir(exist_ok=True); md.mkdir(exist_ok=True)
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model = AccentMLP(cfg['hidden'], cfg['dropout'])
            opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=cfg['weight_decay'])
            loader = DataLoader(TensorDataset(xt,yt,torch.from_numpy(weights)), batch_size=BATCH_SIZE,
                                shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
            best_state = None; best_epoch = 0; best_f1 = -1.; best_loss = float('inf'); stale = 0
            history = []
            print(f'\nRUN {len(summaries)+1}/12: {run}', flush=True)
            for epoch in range(1,MAX_EPOCHS+1):
                model.train()
                weighted_loss_sum = 0.
                for xb,yb,wb in loader:
                    opt.zero_grad(set_to_none=True)
                    per = nn.functional.cross_entropy(model(xb),yb,reduction='none')
                    # Weights have global training mean 1; average weighted losses per batch.
                    loss = (per * wb).mean()
                    assert torch.isfinite(loss)
                    loss.backward(); opt.step()
                    weighted_loss_sum += float(loss.item())*len(yb)
                tm,_,_ = evaluate(model,xt,yt)
                v,_,_ = evaluate(model,xv,yv)
                history.append(dict(epoch=epoch, training_accuracy=tm['accuracy'], validation_accuracy=v['accuracy'],
                    training_loss=tm['loss'], validation_loss=v['loss'], weighted_training_objective=weighted_loss_sum/len(yt),
                    training_macro_f1=tm['macro_f1'], validation_macro_f1=v['macro_f1'],
                    **{k:v[k] for k in ['american_recall','australian_recall','british_recall','minimum_recall']}))
                improved = v['macro_f1'] > best_f1+1e-12 or (abs(v['macro_f1']-best_f1)<=1e-12 and v['loss']<best_loss-1e-12)
                if improved:
                    best_state = {k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
                    best_epoch=epoch; best_f1=v['macro_f1']; best_loss=v['loss']; stale=0
                else:
                    stale+=1
                if epoch==1 or epoch%5==0 or improved:
                    print(f"Epoch {epoch:3d} | Train {tm['accuracy']*100:6.2f}% | Val {v['accuracy']*100:6.2f}% | F1 {v['macro_f1']:.4f} | AU {v['australian_recall']*100:6.2f}%"+(' | BEST' if improved else ''),flush=True)
                if stale>=PATIENCE: break
            assert best_state is not None
            model.load_state_dict(best_state, strict=True)
            tm,_,_=evaluate(model,xt,yt)
            v,pred,probs=evaluate(model,xv,yv)
            assert abs(v['macro_f1']-best_f1)<1e-10
            torch.save(best_state, md/'model.pt')
            joblib.dump(scaler,md/'scaler.joblib',compress=3)
            reloaded=AccentMLP(cfg['hidden'],cfg['dropout'])
            reloaded.load_state_dict(torch.load(md/'model.pt',map_location='cpu',weights_only=True),strict=True)
            reloaded_xv=torch.from_numpy(joblib.load(md/'scaler.joblib').transform(X[va]).astype(np.float32))
            _,rp,rprobs=evaluate(reloaded,reloaded_xv,yv)
            assert np.array_equal(rp,pred) and np.array_equal(rprobs,probs)
            cfg_out=dict(dataset='MIKU_4047_701515', run=run, seed=seed, configuration=key, **cfg,
                input_dim=192, num_classes=3, label_mapping=MAPPING, optimizer='Adam', learning_rate=LR,
                batch_size=BATCH_SIZE, maximum_epochs=MAX_EPOCHS, patience=PATIENCE,
                class_speaker_weighting=True, class_weight_totals=totals, scaler_fit_on='train_only',
                encoder='speechbrain/spkrec-ecapa-voxceleb', encoder_fine_tuned=False, embedding_normalize=False,
                selected_epoch=best_epoch, selection_metric='validation_macro_f1_then_unweighted_cross_entropy',
                feature_sha256=hashes[FEATURES/'embeddings.npy'], split_sha256=hashes[FEATURES/'splits.npy'], test_is_retrospective=True, model_sha256=sha(md/'model.pt'),
                scaler_sha256=sha(md/'scaler.joblib'), test_evaluated=False)
            save_json(md/'config.json',cfg_out)
            h=pd.DataFrame(history); h.to_csv(rd/'history.csv',index=False)
            p=vm.copy(); p['predicted_accent']=[ACCENTS[i] for i in pred]; p['correct']=pred==yv.numpy()
            for i,a in enumerate(ACCENTS): p['probability_'+a]=probs[:,i]
            p.to_csv(rd/'validation_predictions.csv',index=False)
            cm=confusion_matrix(yv.numpy(),pred,labels=CLASSES)
            pd.DataFrame(cm,index=ACCENTS,columns=ACCENTS).to_csv(rd/'confusion_matrix.csv')
            (rd/'classification_report.txt').write_text(classification_report(yv.numpy(),pred,labels=CLASSES,target_names=ACCENTS,digits=4,zero_division=0),encoding='utf-8')
            plot_history(h,best_epoch,rd)
            assert cm.sum()==607
            old_metrics,_,_=evaluate(model,xv[old],yv[old])
            added_metrics,_,_=evaluate(model,xv[added],yv[added])
            summary=dict(original_133_validation_accuracy=old_metrics['accuracy'], added_474_validation_accuracy=added_metrics['accuracy'], original_133_validation_metrics=old_metrics, added_474_validation_metrics=added_metrics, run=run,configuration=key,seed=seed,best_epoch=best_epoch,epochs_completed=len(h),
                training_accuracy=tm['accuracy'],training_macro_f1=tm['macro_f1'],validation_accuracy=v['accuracy'],
                validation_macro_f1=v['macro_f1'],validation_loss=v['loss'],
                **{k:v[k] for k in ['american_recall','australian_recall','british_recall','minimum_recall']},
                generalization_gap=tm['accuracy']-v['accuracy'],classifier_parameters=sum(t.numel() for t in model.parameters()),
                classifier_size_bytes=(md/'model.pt').stat().st_size,model_reload_verification=True,
                processing_seconds=time.perf_counter()-run_start,test_evaluated=False)
            save_json(rd/'training_summary.json',summary); summaries.append(summary)
            pd.DataFrame(summaries).to_csv(RESULTS/'individual_runs.csv',index=False)
            print(f"Selected epoch: {best_epoch} | Train {tm['accuracy']*100:.2f}% | Val {v['accuracy']*100:.2f}% | Macro F1 {v['macro_f1']:.4f}")
            print('Recall US/AU/UK:', ' / '.join(f"{v[a+'_recall']*100:.2f}%" for a in ACCENTS))
            print(f"Original 133 validation accuracy: {old_metrics['accuracy']:.2%} | Added 474: {added_metrics['accuracy']:.2%}")
            print('Confusion matrix:\n',cm,'\nSaved model verification: PASS',flush=True)
    runs=pd.DataFrame(summaries).sort_values(['validation_macro_f1','minimum_recall','validation_accuracy'],ascending=False)
    runs.to_csv(RESULTS/'individual_runs.csv',index=False)
    cols=['validation_accuracy','validation_macro_f1','american_recall','australian_recall','british_recall','minimum_recall','generalization_gap']
    conf=[]
    for key,g in runs.groupby('configuration'):
        assert len(g)==3
        row={'configuration':key,'runs':len(g)}
        for c in cols:
            row['mean_'+c]=float(g[c].mean()); row['std_'+c]=float(g[c].std(ddof=0))
        conf.append(row)
    configurations=pd.DataFrame(conf).sort_values('mean_validation_macro_f1',ascending=False)
    configurations.to_csv(RESULTS/'configuration_comparison.csv',index=False)
    classical_rows=pd.DataFrame(classical['all_model_results']).rename(columns={'family':'run'})
    classical_rows['configuration']='classical'
    classical_rows['original_133_validation_accuracy']=classical_rows['original_133_validation_metrics'].map(lambda d:d['accuracy'])
    classical_rows['added_474_validation_accuracy']=classical_rows['added_474_validation_metrics'].map(lambda d:d['accuracy'])
    all_models=pd.concat([runs,classical_rows],ignore_index=True,sort=False).sort_values('validation_macro_f1',ascending=False)
    all_models.to_csv(RESULTS/'all_model_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5))
    pos=np.arange(len(configurations))
    ax.bar(pos,100*configurations.mean_validation_accuracy,yerr=100*configurations.std_validation_accuracy,capsize=4)
    ax.axhline(100*classical['best_validation_accuracy'],linestyle='--',label='Best classical (same split)')
    ax.axhline(90,linestyle=':',label='90% target')
    ax.set(xticks=pos,xticklabels=configurations.configuration,ylabel='Validation accuracy (%)',ylim=(0,100),xlabel='MLP configuration')
    ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(RESULTS/'configuration_accuracy.png',dpi=300); plt.close(fig)
    for p,h in hashes.items(): assert sha(p)==h,p
    best=summaries[0]
    best=max(summaries,key=lambda r:(r['validation_macro_f1'],r['minimum_recall'],r['validation_accuracy']))
    assert len(summaries)==12
    final=dict(status='PASS',stage='mlp_training_4047_701515',dataset='MIKU_4047_701515',training_recordings=2833,validation_recordings=607,
        reserved_test_recordings=607,additional_reserved_test_recordings=600,training_speaker_ids=1370,
        configurations=CONFIGS,seeds=SEEDS,runs_completed=12,encoder_frozen=True,scaler_training_only=True,speaker_id_leakage=0,
        best_run=best,previous_best_mlp_original_133_accuracy=111/133, test_is_retrospective=True,
        best_validation_accuracy=float(runs.validation_accuracy.max()),best_australian_recall=float(runs.australian_recall.max()),
        best_minimum_recall=float(runs.minimum_recall.max()),all_runs=summaries,configuration_statistics=conf,
        original_features_modified=False,additional_test_audio_hash_check='PENDING',test_predictions_generated=False,test_evaluated=False,
        processing_seconds=time.perf_counter()-start)
    save_json(RESULTS/'mlp_training_report.json',final)
    print('\n'+'='*65+'\nMIKU - MLP 4047 70/15/15 FINAL TRAINING REPORT\n'+'='*65)
    show=['run','training_accuracy','validation_accuracy','validation_macro_f1','american_recall','australian_recall','british_recall','minimum_recall','generalization_gap']
    shown=runs[show+['original_133_validation_accuracy','added_474_validation_accuracy']].copy()
    for col in shown.columns:
        if col not in ('run','validation_macro_f1'): shown[col]=(shown[col]*100).round(2)
    print('Percent except macro F1:')
    print(shown.round(4).to_string(index=False))
    print('\nCONFIGURATION MEANS (3 seeds each):')
    print(configurations[['configuration','mean_validation_accuracy','std_validation_accuracy','mean_validation_macro_f1','mean_minimum_recall']].round(4).to_string(index=False))
    print('\nBest run by validation macro F1:',best['run'])
    print('Best validation accuracy:',f"{final['best_validation_accuracy']*100:.2f}%")
    print('Best Australian recall:',f"{final['best_australian_recall']*100:.2f}%")
    print('Best minimum recall:',f"{final['best_minimum_recall']*100:.2f}%")
    print('Original features preserved: PASS\nTest is retrospective: YES\nAdditional test audio hash check: PENDING\nIndependent test evaluated: NO')
    print('Processing seconds:',round(final['processing_seconds'],2))
    print('Results:',RESULTS,'\nModels:',MODELS,'\nStatus: PASS')


if __name__ == '__main__':
    main()
