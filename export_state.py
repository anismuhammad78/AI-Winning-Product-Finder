"""Export trusted project state without API keys or raw API batches."""
import argparse, json, shutil, tempfile
from pathlib import Path
import pandas as pd
from src import pipeline as p


def export_state(source, destination):
    source=Path(source).resolve(); destination=Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Choose a new destination directory.')
    p.configure(source)
    data, prediction_path=p.read_predictions()
    state=json.loads(p.STATE_FILE.read_text()) if p.STATE_FILE.exists() else {}
    destination.mkdir(parents=True)
    models={}
    for category in p.EXPECTED_COUNTS:
        slug=p.slug(category)
        try:
            reference, model, name=p.saved_pair(category)
        except (OSError, ValueError, KeyError, TypeError):
            reference, model, name=Path('/nonexistent'),Path('/nonexistent'),None
        if name and reference.is_file() and model.is_file():
            ref_rel=f'data/processed/{slug}_training_scale.csv'
            mod_rel=f'models/{slug}_model.pkl'
            for src, rel in [(reference,ref_rel),(model,mod_rel)]:
                target=destination/rel; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,target)
            models[category]={'name':name,'reference':ref_rel,'model':mod_rel,
                              'trained_on':state.get('models',{}).get(category,{}).get('trained_on')}
        latest=prediction_path.parent/f'{slug}_cleaned.csv'
        if not latest.is_file(): latest=source/'data/processed'/f'{slug}_cleaned.csv'
        if latest.is_file():
            target=destination/'data/processed'/f'{slug}_cleaned.csv'; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(latest,target)
        for suffix in ('validation','evaluation'):
            rel=f'reports/{slug}_{suffix}.csv'
            for candidate in (prediction_path.parent/f'{slug}_{suffix}.csv',source/rel):
                if candidate.is_file():
                    target=destination/rel; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(candidate,target); break
    # These are generated forecast outputs, not raw API responses.
    top=data.sort_values(['Category','Predicted_Demand','Product_Name'],ascending=[True,False,True]).groupby('Category',sort=False).head(10).copy()
    top['Rank']=top.groupby('Category').cumcount()+1
    pred_rel='reports/live_master_product_predictions.csv'; top_rel='reports/live_all_categories_top10.csv'
    p.atomic_csv(data,destination/pred_rel); p.atomic_csv(top,destination/top_rel)
    p.atomic_json({'predictions':pred_rel,'top10':top_rel,'models':models,
                   'data_collected_on':state.get('data_collected_on'), 'published_at':state.get('published_at',str(data.Refreshed_At.max()))},destination/'reports/active_refresh.json')
    print(f'Exported {len(data)} forecasts and {len(models)} model/reference pairs to {destination}')
    return destination


def compact_in_place(source):
    source=Path(source).resolve()
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        new=Path(tmp)/'new'; old=Path(tmp)/'old'
        export_state(source,new)
        source.rename(old)
        try: new.rename(source)
        except Exception:
            old.rename(source); raise
    p.configure(source)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source'); parser.add_argument('destination')
    a=parser.parse_args(); export_state(a.source,a.destination)
