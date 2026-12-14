"""Reusable exploratory data analysis for a saved category."""
import pandas as pd
from . import pipeline as p

def category_summary(category):
    if category not in p.EXPECTED_COUNTS: raise ValueError('Unknown category')
    _, path = p.read_predictions()
    slug=p.slug(category)
    file=path.parent/f'{slug}_cleaned.csv'
    if not file.exists(): file=p.BASE_DIR/'data/processed'/f'{slug}_cleaned.csv'
    data=pd.read_csv(file,parse_dates=['Week'])
    return data, data.groupby('Product_Name')['Search_Interest'].agg(['mean','max','min','std']).sort_values('mean',ascending=False)
