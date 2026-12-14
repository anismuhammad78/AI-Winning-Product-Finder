"""Offline synthetic fixtures only; no API or private data."""
import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src import pipeline as p
from export_state import export_state
from auto_update import scheduled_due

def fixture():
    dates=pd.date_range('2023-01-01',periods=120,freq='7D')
    batches={}
    for c, groups in p.LIVE_CONFIG.items():
        keys=sorted(p.expected_products(c))
        v={k:20+2*i+3*np.sin(np.arange(len(dates))/7+i) for i,k in enumerate(keys)}
        batches[c]={i:pd.DataFrame({'Week':dates,**{k:v[k] for k in group}}) for i,group in enumerate(groups,1)}
    return batches,dates[-1]+pd.Timedelta(days=7)

class TestPipeline(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(sum(len(x) for x in p.LIVE_CONFIG.values()),16)
        self.assertEqual({c:len(p.expected_products(c)) for c in p.LIVE_CONFIG},p.EXPECTED_COUNTS)
    def test_feature_target(self):
        batches,as_of=fixture(); c='Electronics'
        aligned,_=p.rebuild_api(p.batch_wide(batches[c],as_of),c)
        cleaned=p.to_master(aligned,c)
        training,future,features=p.create_features(cleaned)
        self.assertEqual(len(features),13); self.assertEqual(len(future),17)
        row=training.iloc[0]; product=cleaned[cleaned.Product_Name==row.Product_Name]
        target=product[(product.Week>row.Week)&(product.Week<=row.Week+pd.Timedelta(weeks=4))].Search_Interest.mean()
        self.assertAlmostEqual(row.Future_Demand,target)
    def test_full_refresh_restore_and_failure(self):
        batches,as_of=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'state'; p.configure(root)
            source=root/'data/live'/f'refresh_{as_of:%Y%m%d}'
            with patch.object(p,'collect_batches',return_value=(batches,source)):
                predictions,top=p.refresh_project('cached',True)
                self.assertEqual(len(predictions),69); self.assertEqual(len(top),50)
                with patch.object(p,'train_model',side_effect=AssertionError('unexpected training')):
                    p.refresh_project('cached',False)
                self.assertEqual(len(p.read_predictions()[0]),69)
                state=p.STATE_FILE.read_bytes()
            with patch.object(p,'collect_batches',side_effect=RuntimeError('simulated API outage')):
                with self.assertRaises(RuntimeError): p.refresh_project('api')
            self.assertEqual(p.STATE_FILE.read_bytes(),state)
            exported=export_state(root,Path(tmp)/'exported'); p.configure(exported)
            self.assertEqual(len(p.read_predictions()[0]),69)
            self.assertEqual(len(json.loads(p.STATE_FILE.read_text())['models']),5)
    def test_schedule(self):
        days=pd.date_range('2026-12-01',periods=31)
        self.assertIn(sum(scheduled_due(day) for day in days),(10,11))
if __name__=='__main__': unittest.main()
