"""Pakistan market forecasting pipeline, adapted from the original Colab project."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json, os, time
import pandas as pd
import numpy as np
import requests, joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

EXPECTED_COUNTS = {'Electronics':17, 'Fashion':13, 'Beauty & Personal Care':13,
                   'Home & Kitchen':13, 'Sports & Fitness':13}

def configure(base_dir):
    """Switch storage root to a trusted local directory or mounted Drive."""
    global BASE_DIR, REPORT_DIR, MODEL_DIR, STATE_FILE, LEGACY_FILE, LIVE_ROOT
    BASE_DIR=Path(base_dir).expanduser().resolve()
    REPORT_DIR=BASE_DIR/'reports'; MODEL_DIR=BASE_DIR/'models'
    STATE_FILE=REPORT_DIR/'active_refresh.json'
    LEGACY_FILE=REPORT_DIR/'live_master_product_predictions.csv'
    LIVE_ROOT=BASE_DIR/'data/live'

configure(os.getenv('WPF_STATE_DIR', str(Path(__file__).resolve().parents[1]/'state')))

LIVE_CONFIG = {'Electronics': [['Wireless Earbuds',
                  'Smart Watch',
                  'Power Bank',
                  'Bluetooth Speaker',
                  'Wireless Charger'],
                 ['Smart Bulb',
                  'Mini Projector',
                  'Gaming Mouse',
                  'Wireless Keyboard',
                  'USB Hub'],
                 ['Smart Bulb',
                  'LED Desk Lamp',
                  'Portable Mini Fan',
                  'Bluetooth Headphones',
                  'Digital Camera'],
                 ['Smart Watch',
                  'Smart Bulb',
                  'WiFi Router',
                  'Security Camera',
                  'Gaming Headset']],
 'Fashion': [['Sneakers', 'T Shirt', 'Jeans', 'Hoodie', 'Sunglasses'],
             ['Sneakers', 'Handbag', 'Wallet', 'Polo Shirt', 'Cargo Pants'],
             ['Sneakers', 'Abaya', 'Shawl', 'Kurta', 'Sandals']],
 'Beauty & Personal Care': [['Face Wash', 'Sunscreen', 'Hair Serum', 'Shampoo', 'Lipstick'],
                            ['Face Wash',
                             'Hair Dryer',
                             'Hair Straightener',
                             'Moisturizer',
                             'Perfume'],
                            ['Face Wash',
                             'Makeup Brush',
                             'Beard Trimmer',
                             'Vitamin C Serum',
                             'Hair Oil']],
 'Home & Kitchen': [['Electric Kettle',
                     'Air Fryer',
                     'Rice Cooker',
                     'Vegetable Chopper',
                     'Sandwich Maker'],
                    ['Electric Kettle',
                     'Water Bottle',
                     'Lunch Box',
                     'Kitchen Scale',
                     'Pressure Cooker'],
                    ['Electric Kettle',
                     'Portable Blender',
                     'Storage Organizer',
                     'Oil Spray Bottle',
                     'Non Stick Pan']],
 'Sports & Fitness': [['Dumbbells',
                       'Yoga Mat',
                       'Resistance Bands',
                       'Skipping Rope',
                       'Treadmill'],
                      ['Dumbbells', 'Gym Gloves', 'Hand Gripper', 'Gym Bag', 'Exercise Bike'],
                      ['Dumbbells',
                       'Cricket Bat',
                       'Football Boots',
                       'Boxing Gloves',
                       'Badminton Racket']]}
REFERENCES = {'Fashion':'Sneakers','Beauty & Personal Care':'Face Wash',
              'Home & Kitchen':'Electric Kettle','Sports & Fitness':'Dumbbells'}
ALIGNMENT_LIMIT = 20.0


def slug(category):
    return category.lower().replace(' ','_')

def expected_products(category):
    return {p for batch in LIVE_CONFIG[category] for p in batch}

def pk_today():
    return pd.Timestamp.now(tz='Asia/Karachi').tz_localize(None).normalize()

def atomic_csv(data, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    data.to_csv(tmp,index=False)
    os.replace(tmp,path)

def atomic_json(data,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf-8')
    os.replace(tmp,path)

def validate_batch(data,products):
    data=data.copy()
    if set(data.columns) != set(['Week']+products):
        raise ValueError('Unexpected batch product columns.')
    data['Week']=pd.to_datetime(data['Week'],errors='raise')
    if data['Week'].isna().any() or data['Week'].duplicated().any():
        raise ValueError('Invalid or duplicate weeks.')
    data=data.sort_values('Week').reset_index(drop=True)
    for p in products:
        data[p]=pd.to_numeric(data[p].replace('<1',0.5),errors='raise')
    scores=data[products].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores<0).any() or (scores>100).any():
        raise ValueError('Invalid raw Google Trends scores.')
    if len(data)<100 or not data['Week'].diff().dropna().eq(pd.Timedelta(days=7)).all():
        raise ValueError('Expected a continuous weekly series with at least 100 weeks.')
    return data[['Week']+products]

def fetch_batch(products, key, date_range):
    params={'engine':'google_trends','q':','.join(products),'geo':'PK','date':date_range,
            'data_type':'TIMESERIES','api_key':key,'no_cache':'true'}
    try:
        response=requests.get('https://serpapi.com/search.json',params=params,timeout=90)
    except requests.RequestException:
        raise RuntimeError('API network failure (key not printed).') from None
    if not response.ok:
        raise RuntimeError(f'API HTTP status {response.status_code}; check quota or key.')
    try:
        timeline=response.json().get('interest_over_time',{}).get('timeline_data',[])
    except ValueError:
        raise RuntimeError('API returned invalid JSON.') from None
    if not timeline:
        raise RuntimeError('API returned no timeline; check API account and quota.')
    records=[]
    for item in timeline:
        row={'Week':pd.to_datetime(int(item['timestamp']),unit='s').normalize()}
        for value in item['values']:
            row[value['query']]=0.5 if str(value.get('value','')).strip()=='<1' else value.get('extracted_value')
        records.append(row)
    return validate_batch(pd.DataFrame(records),products)

def collect_batches(mode='cached', api_key=None):
    LIVE_ROOT.mkdir(parents=True, exist_ok=True)
    if mode not in ('api','cached'):
        raise ValueError('Choose api or cached.')
    today=pk_today()
    if mode=='cached':
        folders=sorted(LIVE_ROOT.glob('refresh_*'),reverse=True)
        folder=next((p for p in folders if all((p/f'{slug(c)}_batch_{i}.csv').is_file()
                    for c,b in LIVE_CONFIG.items() for i in range(1,len(b)+1))),None)
        if folder is None:
            raise FileNotFoundError('No complete cached API batch set. Choose api mode to recover without CSV upload.')
    else:
        folder=LIVE_ROOT / f'refresh_{today:%Y%m%d}'
        folder.mkdir(exist_ok=True)
    key=None
    date_range=f'{today-pd.DateOffset(years=5):%Y-%m-%d} {today:%Y-%m-%d}'
    batches={}
    for category, lists in LIVE_CONFIG.items():
        batches[category]={}
        for i,products in enumerate(lists,1):
            path=folder/f'{slug(category)}_batch_{i}.csv'
            if path.exists():
                data=validate_batch(pd.read_csv(path),products)
            elif mode=='api':
                if key is None:
                    key = api_key or os.environ.get('SERPAPI_KEY')
                    if not key or not key.strip():
                        raise ValueError('Set SERPAPI_KEY in your environment or Colab Secrets.')
                data=fetch_batch(products,key,date_range)
                atomic_csv(data,path)
                time.sleep(2)
            else:
                raise FileNotFoundError(path)
            batches[category][i]=data
            print(category, 'batch',i,':',data.shape)
    return batches,folder



def validate_predictions(data):
    required = {'Category','Product_Name','Current_Demand','Predicted_Demand','Expected_Growth',
                'Model','Week','Forecast_Start','Forecast_End','Refreshed_At'}
    if not required.issubset(data.columns):
        raise ValueError(f'Missing prediction columns: {sorted(required - set(data.columns))}')
    if data.groupby('Category')['Product_Name'].nunique().to_dict() != EXPECTED_COUNTS or len(data) != 69:
        raise ValueError('Expected 69 unique category/product records across five categories.')
    if data.duplicated(['Category','Product_Name']).any():
        raise ValueError('Duplicate product records.')
    for col in ['Current_Demand','Predicted_Demand']:
        values = pd.to_numeric(data[col], errors='raise')
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f'Invalid values in {col}.')
    for col in ['Week','Forecast_Start','Forecast_End','Refreshed_At']:
        if pd.to_datetime(data[col], errors='raise', utc=True).isna().any():
            raise ValueError(f'Missing dates in {col}.')
    if not data['Model'].notna().all():
        raise ValueError('Missing model name.')
    return data

def read_predictions():
    # A successful new refresh publishes its manifest only after all five categories pass.
    candidates = []
    errors = []
    if STATE_FILE.exists():
        try:
            state = json.loads(STATE_FILE.read_text())
            active_path = BASE_DIR / state['predictions']
            if not active_path.is_file():
                raise FileNotFoundError(active_path)
            candidates.append(active_path)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            errors.append(f'Active refresh unavailable: {type(exc).__name__}')
    candidates.append(LEGACY_FILE)
    candidates.extend(sorted((BASE_DIR / 'data/live').glob('refresh_*/product_predictions.csv'), reverse=True))
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        try:
            data = validate_predictions(pd.read_csv(path))
            if errors:
                print('Warning: using a previous valid snapshot; check refresh files.')
            return data, path
        except (ValueError, OSError, KeyError) as exc:
            errors.append(f'{path.name}: {exc}')
    raise RuntimeError('No valid saved live prediction file. Check Drive or use the optional refresh/recovery cells. ' + '; '.join(errors))



def batch_wide(raw,as_of):
    # Use collection date, not today's date, for cached data; a partial old week
    # never becomes complete merely because the notebook was reopened later.
    result={}
    for i,data in raw.items():
        complete=data[data['Week']+pd.Timedelta(days=7)<=as_of].set_index('Week').sort_index()
        result[i]=complete
    first=next(iter(result.values())).index
    if len(first)<100 or any(not d.index.equals(first) for d in result.values()):
        raise ValueError('Batch dates differ or too few complete weeks. Recollect using identical date ranges.')
    return result

def relative_error(old,new):
    denom=np.abs(np.asarray(old,dtype=float)).sum()
    return float(np.abs(np.asarray(old)-np.asarray(new)).sum()/denom*100) if denom>0 else float('inf')

def factor_for(old,new,min_points=12):
    valid=(old>0)&(new>0)
    if valid.sum()<min_points:
        raise ValueError('Insufficient positive anchor observations.')
    factor=float(old[valid].sum()/new[valid].sum())
    if not np.isfinite(factor) or factor<=0:
        raise ValueError('Invalid normalization factor.')
    return factor

def align_existing(wide,historical):
    old=historical.pivot(index='Week',columns='Product_Name',values='Search_Interest').sort_index()
    aligned={}; logs=[]
    for i,data in wide.items():
        dates=old.index.intersection(data.index).sort_values()[-104:]
        common=old.columns.intersection(data.columns)
        candidates=[]
        for p in common:
            a=old.loc[dates,p]; b=data.loc[dates,p]
            valid=(a>0)&(b>0)
            if valid.sum()<12 or b[valid].median()<3:
                continue
            factor=factor_for(a,b)
            error=relative_error(a,b*factor)
            overall=relative_error(old.loc[dates,common],data.loc[dates,common]*factor)
            candidates.append((max(error,overall),-float(b[valid].median()),p,factor))
        if not candidates:
            raise ValueError(f'Batch {i}: no reliable historical reference.')
        error,_,anchor,factor=min(candidates)
        if error>ALIGNMENT_LIMIT:
            raise ValueError(f'Batch {i}: historical alignment {error:.2f}% exceeds {ALIGNMENT_LIMIT}%.')
        aligned[i]=data*factor
        logs.append({'Batch':i,'Reference':anchor,'Scale_Factor':factor,'Alignment_Error_Percent':error,'Method':'Historical scale'})
    return aligned,logs

def rebuild_api(wide,category):
    order=[1,4,2,3] if category=='Electronics' else [1,2,3]
    aligned={}; logs=[]
    for i in order:
        data=wide[i]
        if i==1:
            aligned[i]=data.copy()
            logs.append({'Batch':i,'Reference':'Base batch','Scale_Factor':1.0,'Alignment_Error_Percent':0.0,'Method':'API base'})
            continue
        if category=='Electronics':
            anchor='Smart Watch' if 'Smart Watch' in data.columns else 'Smart Bulb'
            base=aligned[1 if anchor=='Smart Watch' else 4]
        else:
            anchor=REFERENCES[category]; base=aligned[1]
        n=int(len(data)*0.60)
        factor=factor_for(base[anchor].iloc[:n],data[anchor].iloc[:n])
        normalized=data*factor
        error=relative_error(base[anchor].iloc[n:],normalized[anchor].iloc[n:])
        if not np.isfinite(error) or error>ALIGNMENT_LIMIT:
            raise ValueError(f'{category}, batch {i}: API anchor {anchor} failed alignment ({error:.2f}%).')
        aligned[i]=normalized
        logs.append({'Batch':i,'Reference':anchor,'Scale_Factor':factor,'Alignment_Error_Percent':error,'Method':'API rebuild'})
    return aligned,logs

def to_master(aligned,category):
    order=[1,4,2,3] if category=='Electronics' else [1,2,3]
    merged=pd.concat([aligned[i] for i in order],axis=1)
    merged=merged.loc[:,~merged.columns.duplicated()]
    if set(merged.columns)!=expected_products(category):
        raise ValueError(f'{category}: incorrect products.')
    data=merged.reset_index().melt(id_vars='Week',var_name='Product_Name',value_name='Search_Interest')
    data['Category']=category; data['Country']='Pakistan'
    values=data['Search_Interest'].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values<0).any() or data.duplicated(['Product_Name','Week']).any():
        raise ValueError('Invalid normalized data.')
    return data.sort_values(['Product_Name','Week']).reset_index(drop=True)

def create_features(data):

    data = data.copy()
    data["Week"] = pd.to_datetime(data["Week"])
    data = data.sort_values(["Product_Name", "Week"]).reset_index(drop=True)

    grouped = data.groupby(
        "Product_Name"
    )["Search_Interest"]

    # Lag features
    for lag in [1, 2, 3, 4, 12]:
        data[f"Lag_{lag}"] = grouped.shift(lag)

    # Rolling features
    data["Rolling_Mean_4"] = grouped.transform(
        lambda x: x.rolling(4).mean()
    )

    data["Rolling_Mean_12"] = grouped.transform(
        lambda x: x.rolling(12).mean()
    )

    data["Rolling_Std_4"] = grouped.transform(
        lambda x: x.rolling(4).std()
    )

    # Growth and seasonal features
    data["Growth_4"] = (
        data["Search_Interest"] - data["Lag_4"]
    )

    data["Month"] = data["Week"].dt.month

    data["Week_of_Year"] = (
        data["Week"].dt.isocalendar().week.astype(int)
    )

    # Future demand target
    future = pd.concat(
        [grouped.shift(-i) for i in range(1, 5)],
        axis=1
    )

    data["Future_Demand"] = future.mean(
        axis=1, skipna=False
    )

    features = [
        "Product_Name",
        "Search_Interest",
        "Lag_1",
        "Lag_2",
        "Lag_3",
        "Lag_4",
        "Lag_12",
        "Rolling_Mean_4",
        "Rolling_Mean_12",
        "Rolling_Std_4",
        "Growth_4",
        "Month",
        "Week_of_Year"
    ]

    training_data = data.dropna(
        subset=features + ["Future_Demand"]
    ).copy()

    prediction_data = data[
        data["Week"] == data["Week"].max()
    ].dropna(subset=features).copy()

    return training_data, prediction_data, features



def train_model(data,features):
    weeks=pd.DatetimeIndex(data['Week'].unique()).sort_values()
    train_end=weeks[int(len(weeks)*.70)]; val_end=weeks[int(len(weeks)*.85)]
    target_end=data['Week']+pd.Timedelta(weeks=4)
    train=data[target_end<train_end]
    val=data[(data['Week']>=train_end)&(target_end<val_end)]
    test=data[data['Week']>=val_end]
    if min(len(train),len(val),len(test))==0:
        raise ValueError('Insufficient chronological training/validation/test data.')
    pre=ColumnTransformer([('product',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Product_Name'])],remainder='passthrough')
    algorithms={'Linear Regression':LinearRegression(),
                'Random Forest':RandomForestRegressor(n_estimators=200,max_depth=12,random_state=42,n_jobs=2),
                'XGBoost':XGBRegressor(n_estimators=200,learning_rate=.05,max_depth=5,objective='reg:squarederror',random_state=42,n_jobs=2)}
    results=[]; trained={}
    for name,algorithm in algorithms.items():
        model=Pipeline([('preprocessing',clone(pre)),('model',algorithm)])
        model.fit(train[features],train['Future_Demand'])
        pred=np.maximum(model.predict(val[features]),0)
        results.append({'Model':name,'Validation_MAE':mean_absolute_error(val['Future_Demand'],pred)})
        trained[name]=model
    comparison=pd.DataFrame(results).sort_values('Validation_MAE').reset_index(drop=True)
    best_name=comparison.iloc[0]['Model']
    baseline_val=mean_absolute_error(val['Future_Demand'],val['Rolling_Mean_4'])
    comparison=pd.concat([comparison,pd.DataFrame([{'Model':'Historical Average','Validation_MAE':baseline_val}])],ignore_index=True).sort_values('Validation_MAE')
    development=data[target_end<val_end]
    best=clone(trained[best_name]).fit(development[features],development['Future_Demand'])
    actual=test['Future_Demand'].to_numpy()
    predicted=np.maximum(best.predict(test[features]),0)
    baseline=test['Rolling_Mean_4'].to_numpy()
    def evaluate(name,values):
        ranked=test[['Week','Product_Name']].copy()
        ranked['Actual']=actual; ranked['Predicted']=values
        matches=[]
        for _,group in ranked.groupby('Week'):
            a=set(group.sort_values(['Actual','Product_Name'],ascending=[False,True]).head(10)['Product_Name'])
            b=set(group.sort_values(['Predicted','Product_Name'],ascending=[False,True]).head(10)['Product_Name'])
            matches.append(len(a&b)/10*100)
        return {'Model':name,'MAE':mean_absolute_error(actual,values),'RMSE':np.sqrt(mean_squared_error(actual,values)),
                'R2':r2_score(actual,values),'Top10_Match_Percent':np.mean(matches)}
    evaluation=pd.DataFrame([evaluate(best_name,predicted),evaluate('Historical Average',baseline)])
    final=clone(best).fit(data[features],data['Future_Demand'])
    return final,best_name,comparison,evaluation

def legacy_pair(category):
    name=slug(category)
    historical=BASE_DIR/'data/processed'/f'{name}_cleaned.csv'
    model_path=MODEL_DIR/('best_model.pkl' if category=='Electronics' else f'{name}_model.pkl')
    if category=='Electronics':
        model_name=json.loads((MODEL_DIR/'model_info.json').read_text())['best_ml_model'] if (MODEL_DIR/'model_info.json').exists() else None
    else:
        report=REPORT_DIR/f'{name}_validation.csv'
        model_name=pd.read_csv(report).sort_values('Validation_MAE').iloc[0]['Model'] if report.exists() else None
    # Recover the repaired API model AND the exact dated scale used by the original notebook.
    if LEGACY_FILE.exists():
        previous=pd.read_csv(LEGACY_FILE)
        previous=previous[previous['Category']==category]
        if not previous.empty and previous.iloc[0].get('Calibration_Method')=='API Retrained Model':
            stamp=pd.Timestamp(previous.iloc[0]['Refreshed_At']).strftime('%Y%m%d')
            repaired=LIVE_ROOT/f'refresh_{stamp}'/f'{name}_api_rebuilt.csv'
            repaired_model=MODEL_DIR/f'{name}_api_model.pkl'
            if repaired.exists() and repaired_model.exists():
                return repaired,repaired_model,previous.iloc[0]['Model']
    return historical,model_path,model_name

def saved_pair(category):
    if STATE_FILE.exists():
        try:
            entry=json.loads(STATE_FILE.read_text()).get('models',{}).get(category)
            if entry:
                return BASE_DIR/entry['reference'],BASE_DIR/entry['model'],entry['name']
        except (ValueError, KeyError, OSError, TypeError):
            pass
    return legacy_pair(category)

def predict_category(model,name,category,cleaned,method,as_of):
    _,future,features=create_features(cleaned)
    if list(model.feature_names_in_)!=features or set(future['Product_Name'])!=expected_products(category):
        raise ValueError('Model feature or product mismatch.')
    result=future.drop(columns=['Future_Demand']).copy()
    result['Predicted_Demand']=np.maximum(model.predict(result[features]),0)
    result['Current_Demand']=result['Rolling_Mean_4']
    result['Expected_Growth']=(result['Predicted_Demand']-result['Current_Demand'])/result['Current_Demand'].replace(0,np.nan)*100
    result['Model']=name
    result['Forecast_Start']=result['Week']+pd.Timedelta(days=7)
    result['Forecast_End']=result['Week']+pd.Timedelta(days=34)
    result['Data_Source']='Google Trends via SerpApi'
    result['Calibration_Method']=method
    result['Refreshed_At']=pd.Timestamp.now(tz='Asia/Karachi').isoformat()
    result['Data_Collected_On']=str(as_of.date())
    if not np.isfinite(result['Predicted_Demand']).all():
        raise ValueError('Non-finite predictions.')
    return result



def refresh_project(mode='cached', force_retrain=False, api_key=None):
    batches,source=collect_batches(mode, api_key=api_key)
    as_of=pd.Timestamp(datetime.strptime(source.name.removeprefix('refresh_'),'%Y%m%d'))
    run_id=datetime.now(ZoneInfo('Asia/Karachi')).strftime('%Y%m%d_%H%M%S_%f')
    snapshot=BASE_DIR/'data/live/snapshots'/run_id
    snapshot.mkdir(parents=True,exist_ok=False)
    entries={}; predictions=[]; logs=[]
    for category,raw in batches.items():
        print('\nProcessing:',category)
        name=slug(category)
        wide=batch_wide(raw,as_of)
        if mode=='api' and (as_of-next(iter(wide.values())).index.max()).days>14:
            raise ValueError('API returned stale complete weeks; previous results preserved.')
        model=None; model_name=None; reference_path=None; model_path=None
        prior_entry={}
        if STATE_FILE.exists():
            try: prior_entry=json.loads(STATE_FILE.read_text()).get('models',{}).get(category,{})
            except (ValueError,OSError,TypeError): pass
        trained_on=prior_entry.get('trained_on')
        method='Historical Scale Alignment'
        try:
            reference_path,model_path,model_name=saved_pair(category)
            historical=pd.read_csv(reference_path,parse_dates=['Week'])
            aligned,report=align_existing(wide,historical)
        except (ValueError,KeyError,OSError,TypeError) as exc:
            print('Saved scale unavailable or unreliable:',type(exc).__name__,str(exc))
            try:
                aligned,report=rebuild_api(wide,category)
            except ValueError:
                if category != 'Electronics' or mode != 'api':
                    raise
                print('Weak Electronics bridge; testing direct Smart Watch reference.')
                key = api_key or os.environ.get('SERPAPI_KEY')
                if not key:
                    raise ValueError('API key required for alternate Electronics reference.')
                date_range=f'{as_of-pd.DateOffset(years=5):%Y-%m-%d} {as_of:%Y-%m-%d}'
                alternate = dict(raw)
                for batch_number in (2,3):
                    products = ['Smart Watch' if p=='Smart Bulb' else p for p in LIVE_CONFIG[category][batch_number-1]]
                    path=source/f'electronics_direct_batch_{batch_number}.csv'
                    if path.exists():
                        alternate[batch_number]=validate_batch(pd.read_csv(path),products)
                    else:
                        alternate[batch_number]=fetch_batch(products,key,date_range)
                        atomic_csv(alternate[batch_number],path)
                        time.sleep(2)
                aligned,report=rebuild_api(batch_wide(alternate,as_of),category)
            method='API Retrained Model' 
            model_path=None
        cleaned=to_master(aligned,category)
        training,future,features=create_features(cleaned)
        if model_path is not None and not force_retrain:
            try:
                # Only load trusted model files saved by your own project.
                model=joblib.load(model_path)
                if not model_name or list(model.feature_names_in_)!=features:
                    raise ValueError('Model metadata or features incompatible.')
                known=set(model.named_steps['preprocessing'].named_transformers_['product'].categories_[0])
                if known!=expected_products(category):
                    raise ValueError('Saved model product vocabulary differs.')
                # Check that the saved model can actually predict before publishing.
                check=model.predict(future[features])
                if not np.isfinite(check).all():
                    raise ValueError('Non-finite saved model output.')
            except Exception as exc:
                print('Saved model cannot be reused:',type(exc).__name__,'; retraining.')
                model=None
        if model is None:
            model,model_name,comparison,evaluation=train_model(training,features)
            print('Validation results:'); print(comparison.round(4).to_string(index=False))
            print('Held-out test results:'); print(evaluation.round(4).to_string(index=False))
            atomic_csv(comparison,snapshot/f'{name}_validation.csv')
            atomic_csv(evaluation,snapshot/f'{name}_evaluation.csv')
            model_path=snapshot/f'{name}_model.pkl'
            joblib.dump(model,model_path)
            trained_on=str(as_of.date())
            reference_path=snapshot/f'{name}_training_scale.csv'
            atomic_csv(cleaned,reference_path)
            if method!='API Retrained Model': method='Retrained on aligned data'
        else:
            print('Reused saved model:',model_name)
        atomic_csv(cleaned,snapshot/f'{name}_cleaned.csv')
        entries[category]={'name':model_name,'reference':str(reference_path.relative_to(BASE_DIR)),
                           'model':str(model_path.relative_to(BASE_DIR)), 'trained_on':trained_on}
        predictions.append(predict_category(model,model_name,category,cleaned,method,as_of))
        logs.extend(dict(row,Category=category) for row in report)
    all_products=validate_predictions(pd.concat(predictions,ignore_index=True))
    if pd.to_datetime(all_products['Week']).nunique()!=1:
        raise ValueError('Categories do not have the same latest complete week.')
    top10=all_products.sort_values(['Category','Predicted_Demand','Product_Name'],ascending=[True,False,True]).groupby('Category',sort=False).head(10).copy()
    top10['Rank']=top10.groupby('Category').cumcount()+1
    if len(top10)!=50:
        raise ValueError('Expected 50 ranked products.')
    prediction_path=snapshot/'product_predictions.csv'
    atomic_csv(all_products,prediction_path)
    atomic_csv(top10,snapshot/'top10_predictions.csv')
    atomic_csv(pd.DataFrame(logs),snapshot/'calibration_report.csv')
    # Publish last, so unsuccessful refreshes never replace the active results.
    atomic_json({'predictions':str(prediction_path.relative_to(BASE_DIR)),
                 'top10':str((snapshot/'top10_predictions.csv').relative_to(BASE_DIR)),
                 'models':entries,'data_collected_on':str(as_of.date()),'published_at':pd.Timestamp.now(tz='Asia/Karachi').isoformat()},STATE_FILE)
    print('\nREFRESH COMPLETED | 69 products | 5 categories | 50 ranked products')
    print('Saved snapshot:',snapshot)
    print('Forecast:',all_products['Forecast_Start'].min(),'to',all_products['Forecast_End'].max())
    return all_products,top10


