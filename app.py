"""Gradio interface. Reads the most recent complete forecast; never calls the API."""
import os
import pandas as pd
import gradio as gr
import plotly.express as px
from src import pipeline

def website_predictions(category):
    data, path = pipeline.read_predictions()
    result = data[data['Category'] == category].sort_values(
        ['Predicted_Demand','Product_Name'], ascending=[False,True]).head(10).reset_index(drop=True)
    if result.empty:
        raise gr.Error('No products found.')
    result['Rank'] = result.index + 1
    row = result.iloc[0]
    start = pd.Timestamp(row['Forecast_Start']).date()
    end = pd.Timestamp(row['Forecast_End']).date()
    today = pd.Timestamp.now(tz='Asia/Karachi').date()
    status = 'Forecast expired — refresh market data.' if end < today else 'Saved forecast (not a new API request).' 
    summary = f"""### Prediction Summary
**Selected category:** {category}

**Highest predicted demand:** {row['Product_Name']}

**ML model:** {row['Model']}

**Forecast:** {start:%d %B %Y} to {end:%d %B %Y}

**Last prediction refresh:** {row['Refreshed_At']}

**Market data collected on:** {row.get('Data_Collected_On', 'See saved forecast dates')}

**Source:** Google Trends via SerpApi

**Status:** {status}
"""
    table = result[['Rank','Product_Name','Current_Demand','Predicted_Demand','Expected_Growth']].round(2)
    table.columns = ['Rank','Product Name','Current Demand','Predicted Demand','Expected Growth (%)']
    fig = px.bar(result, x='Predicted_Demand', y='Product_Name', orientation='h',
                 text_auto='.2f', title=f'Top 10 Winning Products — {category}',
                 color='Predicted_Demand', color_continuous_scale='Greens')
    fig.update_layout(yaxis={'autorange':'reversed'}, xaxis_title='Predicted Search Interest',
                      yaxis_title='Product Name', template='plotly_white', height=500, coloraxis_showscale=False)
    return summary, table, fig

def build_website(data):
    with gr.Blocks(title='AI Winning Product Finder') as website:
        gr.Markdown('# AI Winning Product Finder\n### Pakistan E-Commerce Market 🇵🇰\n**5 categories | 69 products | 28-day forecast**')
        with gr.Row():
            category = gr.Dropdown(choices=sorted(data['Category'].unique()), value='Electronics', label='Select Product Category')
            find = gr.Button('Find Winning Products', variant='primary')
        with gr.Row():
            with gr.Column(scale=1):
                summary = gr.Markdown('Select a category to begin.')
            with gr.Column(scale=2):
                chart = gr.Plot(label='Product Demand Analysis')
        gr.Markdown('## Top 10 Winning Products')
        table = gr.Dataframe(interactive=False, label='AI Prediction Results')
        find.click(website_predictions, inputs=category, outputs=[summary,table,chart])
        website.load(website_predictions, inputs=category, outputs=[summary,table,chart])
        category.change(website_predictions, inputs=category, outputs=[summary,table,chart])
        gr.Markdown('**UET Mardan — BSCS | Machine Learning**\n\nPredicted search interest, not guaranteed sales or profit. Scores are comparable within a category only. Updates require the refresh pipeline.')
    return website


def launch(share=False, password=None, **kwargs):
    data, path = pipeline.read_predictions()
    print(f'PROJECT RESTORED: {len(data)} products | {data.Category.nunique()} categories')
    app=build_website(data)
    password=password or os.getenv('WPF_WEB_PASSWORD')
    if share and not password:
        raise ValueError('Set a password before sharing a public Colab link.')
    auth=('admin',password) if password else None
    app.launch(share=share,auth=auth,**kwargs)
    return app

if __name__=='__main__':
    launch(server_name=os.getenv('WPF_HOST','127.0.0.1'),server_port=int(os.getenv('PORT','7860')))
