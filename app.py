import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from custom_data import load_custom_csv, template_bytes, fit_custom_models, REQUIRED, MAX_BYTES
from analytics import load_data, prepare, fit_models, kpis, discount_table, segment_table, experiment, scenario, CR, BANDS

st.set_page_config(page_title='Revora | Pricing Intelligence',page_icon='◈',layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1440px}[data-testid="stMetric"]{background:#f1f5f9;border:1px solid #dbe3ec;padding:16px;border-radius:10px}[data-testid="stMetric"] *{color:#15243a!important}
[data-testid="stMetricValue"]{font-size:1.7rem!important;line-height:1.35!important;white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
[data-testid="stMetricValue"] > div{white-space:normal!important;overflow:visible!important;text-overflow:clip!important;overflow-wrap:anywhere}
[data-testid="stMetricLabel"] p{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
</style>''',unsafe_allow_html=True)
BLUE='#2563eb'; TEAL='#0f9488'; AMBER='#ea7c32'

def chart(fig):
    fig.update_layout(template='plotly_white',height=420,margin=dict(l=20,r=20,t=50,b=20),legend=dict(orientation='h',y=1.08))
    st.plotly_chart(fig,use_container_width=True)

@st.cache_data
def get_data(): return prepare(load_data())
@st.cache_resource
def models(): return fit_models(get_data())

demo=get_data()
with st.sidebar:
    st.title('◈ REVORA')
    st.caption('Pricing intelligence')
    source=st.radio('Data source',['Demo dataset','Upload your own CSV'],key='data_source')
    custom=source=='Upload your own CSV'
    if not custom:
        st.session_state.pop('custom_file',None)
    else:
        st.caption('Use fictional or anonymized, non-confidential quote data only.')
        st.download_button('Download example CSV',template_bytes(demo),'revora_quote_template.csv','text/csv')
        upload=st.file_uploader('Upload quotation CSV',type=['csv'],key='custom_file',help='Maximum 5 MB / 20,000 rows. One row per quote, including lost quotes.')
    page=st.radio('Workspace',['Executive overview','Pricing intelligence','Elasticity & validation','Pricing experiments','Scenario simulator','Methodology'])
    st.divider()
    st.caption('Independent portfolio project · Garema Dogra')
    st.caption('Independent prototype. No ABB affiliation or internal data. Uploads are processed in this cloud session.')

st.title('REVORA')
st.caption('Industrial robotics pricing intelligence and profitability analytics')
if custom:
    st.info('Custom data mode · processed in this session, not written to project files or shared app caches. Do not upload confidential data to this public cloud app.')
    if upload is None:
        st.subheader('Bring your own data')
        st.write('Download the example CSV from the sidebar, use the same columns, then upload your own quote-level data. Prices and costs must be in INR. Discounts and rebates are decimal rates. A lost quote has zero units ordered.')
        st.code(', '.join(REQUIRED),language=None)
        st.stop()
    try:
        q=load_custom_csv(upload.getvalue())
    except ValueError as exc:
        st.error(str(exc)); st.stop()
    st.success(f'Validated {len(q):,} quotations · {q.customer_id.nunique():,} customers · {q.product_id.nunique():,} products')
else:
    q=demo
    st.caption('Demo dataset · fictional 2024–2025 commercial records')
st.header(page)

def active_models():
    if not custom:
        return models()
    try:
        return fit_custom_models(q)
    except (ValueError, ArithmeticError):
        st.warning('Model unavailable: the custom data did not pass modeling or stability checks. Descriptive analytics remain available.')
        st.stop()


if page in ['Executive overview','Pricing intelligence']:
    a,b=st.columns(2)
    segments=a.multiselect('Customer segments',sorted(q.segment.unique()),default=sorted(q.segment.unique()))
    families=b.multiselect('Product families',sorted(q.family.unique()),default=sorted(q.family.unique()))
    d=q[q.segment.isin(segments)&q.family.isin(families)]
    if d.empty: st.warning('Select at least one segment and product family.'); st.stop()
    k=kpis(d)
    if custom:
        st.download_button('Download selected KPI summary',pd.DataFrame([k]).rename(columns={'sales':'net_sales_inr_crore','profit':'gross_profit_inr_crore','margin':'gross_margin_pct','realization':'price_realization_pct','conversion':'conversion_pct'}).to_csv(index=False),'revora_kpi_summary.csv','text/csv')
    money_cols=st.columns(2)
    money_cols[0].metric('Net sales (INR crore)',f"₹{k['sales']:,.2f}")
    money_cols[1].metric('Gross profit (INR crore)',f"₹{k['profit']:,.2f}")
    ratio_cols=st.columns(3)
    ratio_cols[0].metric('Gross margin',f"{k['margin']:.2f}%")
    ratio_cols[1].metric('Price realization',f"{k['realization']:.2f}%")
    ratio_cols[2].metric('Conversion',f"{k['conversion']:.2f}%")
    if page=='Executive overview':
        monthly=d.groupby('period').agg(Revenue=('net_sales_inr','sum'),Profit=('gross_profit_inr','sum')).reset_index()
        monthly[['Revenue','Profit']]/=CR
        chart(px.line(monthly,x='period',y=['Revenue','Profit'],markers=True,title='Monthly commercial performance',labels={'period':'Month','value':'₹ crore','variable':'Metric'},color_discrete_sequence=[BLUE,TEAL]))
        st.subheader('Customer segment profitability')
        seg=segment_table(d)
        chart(px.bar(seg,x='segment',y='Margin',text_auto='.2f',hover_data=['Revenue','Profit'],color_discrete_sequence=[TEAL],labels={'Margin':'Gross margin (%)','segment':'Segment'}))
        st.dataframe(seg,use_container_width=True,hide_index=True)
    else:
        units=d.units_ordered
        listed=(d.list_price_unit_inr*units).sum()/CR; discounts=(d.discount_unit_inr*units).sum()/CR; rebates=(d.rebate_unit_inr*units).sum()/CR; transfer=(d.transfer_price_unit_inr*units).sum()/CR; delivery=(d.delivery_cost_unit_inr*units).sum()/CR
        chart(go.Figure(go.Waterfall(x=['List sales','Discounts','Invoice sales','Rebates','Net sales','Transfer cost','Delivery cost','Gross profit'],measure=['absolute','relative','total','relative','total','relative','relative','total'],y=[listed,-discounts,0,-rebates,0,-transfer,-delivery,0],decreasing={'marker':{'color':AMBER}},totals={'marker':{'color':TEAL}},increasing={'marker':{'color':BLUE}})).update_layout(title='Price waterfall | ₹ crore'))
        dt=discount_table(d)
        chart(px.line(dt,x='band',y=['Conversion','Margin'],markers=True,category_orders={'band':BANDS},color_discrete_sequence=[BLUE,AMBER],title='Discount effectiveness',labels={'band':'Discount band','value':'Percentage','variable':'Metric'}))
        st.caption('Observed associations, not causal discount effects. Margin is sales-weighted.')
        st.dataframe(dt[['band','quotes','Conversion','Margin']],hide_index=True,use_container_width=True)

elif page=='Elasticity & validation':
    full,model,test,v=active_models(); beta=full.params['log_price_ratio']; ci=full.conf_int().loc['log_price_ratio']
    cols=st.columns(4); cols[0].metric('Estimated elasticity',f'{beta:.4f}'); cols[1].metric('Holdout MAE',f"{v['mae']:.4f}"); cols[2].metric('MAE reduction',f"{v['improvement']:.2f}%"); cols[3].metric('Holdout quotes',v['test'])
    st.caption(f'95% clustered confidence interval: {ci.iloc[0]:.4f} to {ci.iloc[1]:.4f}. '+('Custom model controls for product and segment; chronological holdout begins '+v['cutoff']+'.' if custom else 'Full sample model; holdout uses a separately trained month-of-year model.'))
    changes=np.linspace(-20,20,81); ratio=1+changes/100
    e=pd.DataFrame({'Price change (%)':changes,'Demand index':100*ratio**beta,'Revenue index':100*ratio**(beta+1)})
    chart(px.line(e,x='Price change (%)',y=['Demand index','Revenue index'],title='Demand and revenue sensitivity (baseline = 100)',color_discrete_sequence=[BLUE,AMBER]))
    chart(px.bar(pd.DataFrame({'Model':['Historical average','Revora'],'MAE':[v['base_mae'],v['mae']]}),x='Model',y='MAE',text_auto='.4f',color='Model',color_discrete_sequence=['#94a3b8',BLUE],title='Chronological holdout comparison').update_layout(showlegend=False))
    st.write(f"Training quotes: {v['train']:,} | Actual holdout units: {v['actual_units']:,} | Predicted units: {v['predicted_units']:.2f}")
    st.info('Elasticity is an observational association, not a causal estimate. MAE improvement is against a global historical-average baseline, not an accuracy percentage.')

elif page=='Pricing experiments':
    if custom:
        st.info('A/B experiment inference is available in demo mode only. Custom uploads do not establish randomized treatment assignment or an intended allocation ratio.')
        st.stop()
    g,r,srm,both=experiment(q)
    st.subheader('EXP01 | Control vs treatment')
    st.dataframe(g.round(3),hide_index=True,use_container_width=True)
    a,b=st.columns(2)
    with a: chart(px.bar(g,x='experiment_arm',y='Conversion',text_auto='.2f',color_discrete_sequence=[BLUE],title='Conversion rate (%)'))
    with b: chart(px.bar(g,x='experiment_arm',y='Profit_per_quote',text_auto='.3s',color_discrete_sequence=[TEAL],title='Gross profit per quote (INR)'))
    st.dataframe(r.round(5),hide_index=True,use_container_width=True)
    st.warning(f'Allocation check p = {srm:.6f}; {both} customers appear in both arms. Unexpected imbalance: investigate before treating effects as causal. Clustered standard errors account for repeated customers.')
    st.write('Preliminary recommendation: retain control pending experiment audit. Treatment has lower profit per quote; conversion improvement is not statistically significant at 5%.')

elif page=='Scenario simulator':
    full,model,test,v=active_models(); beta=model.params['log_price_ratio']
    if custom:
        if not np.isfinite(beta) or beta>=0 or not np.isfinite(v['improvement']) or v['improvement']<=0 or model.pvalues['log_price_ratio']>=.05 or full.conf_int().loc['log_price_ratio'].iloc[1]>=0:
            st.warning('Custom model does not provide sufficiently reliable negative price sensitivity or baseline improvement for this simulator. Review the validation page.'); st.stop()
        if ((test.net_price_unit_inr<test.cogs_unit_inr)|(test.net_price_unit_inr>test.list_price_unit_inr)).any():
            st.warning('Some baseline quotes violate cost/list-price guardrails. Resolve them before using the simulator.'); st.stop()
    st.caption(('Custom holdout starting '+v['cutoff'] if custom else 'Holdout quote portfolio · Oct–Dec 2025')+' · fixed unit costs and constant elasticity')
    change=st.slider('Proposed net selling price change (%)',-5.0,5.0,5.0,0.5)
    base=scenario(test,beta,0); selected=scenario(test,beta,change)
    grid=pd.DataFrame([scenario(test,beta,float(x)) for x in np.arange(-5,5.5,.5)])
    best=grid.loc[grid['Gross Profit (Cr)'].idxmax()]
    cols=st.columns(4)
    for col,key,fmt in zip(cols,['Expected Units','Revenue (Cr)','Gross Profit (Cr)','Gross Margin (%)'],['{:.2f}','₹{:.2f} Cr','₹{:.2f} Cr','{:.2f}%']):
        delta=selected[key]-base[key] if 'Margin' in key else ((selected[key]/base[key]-1)*100 if base[key] else float('nan'))
        col.metric(key,fmt.format(selected[key]),f'{delta:+.2f} '+('pp' if 'Margin' in key else '%'))
    fig=px.line(grid,x='Price Change (%)',y='Gross Profit (Cr)',markers=True,title='Gross profit across tested scenarios',color_discrete_sequence=[BLUE]); fig.add_vline(x=change,line_dash='dash',line_color=TEAL); chart(fig)
    if base['Gross Profit (Cr)']>0:
        st.write(f"Best tested adjustment: {best['Price Change (%)']:+.1f}% | Predicted profit uplift: {(best['Gross Profit (Cr)']/base['Gross Profit (Cr)']-1)*100:.2f}%")
    else:
        st.write(f"Best tested adjustment: {best['Price Change (%)']:+.1f}% | Profit difference: ₹{best['Gross Profit (Cr)']-base['Gross Profit (Cr)']:.2f} Cr")
    st.caption(f"Adjusted quotes: {selected['Adjusted Quotes']}; blocked proposals: {selected['Blocked Quotes']}. Proposals outside cost/list-price guardrails retain original price.")
    st.warning('This is the best tested scenario within ±5%, not a global optimum or realized profit. Assumes no changes in quote arrivals, costs, capacity or competitor behavior.')
    st.download_button('Download pricing scenarios',grid.to_csv(index=False),'revora_scenarios.csv','text/csv')

else:
    st.subheader('Data and analytical methods')
    if custom:
        st.write('Custom mode: one row per quotation; prices and costs in INR. Discounts apply to list price and rebates to invoice price. Zero units identifies a lost quote. Derived monetary values are recomputed; transfer price plus delivery cost is treated as unit COGS.')
        st.write('Custom models use product and segment controls, chronological holdout and customer-clustered full-sample inference. No time controls or causal identification are claimed. A/B tests require verified assignment and are demo-only. Uploaded files are not written to disk or shared caches by this application.')
    else:
        st.write('Synthetic robotics data: 12 products, 180 customers, 5,760 quotations, including unsuccessful quotes. DuckDB joins product and customer dimensions to quotes; data generated with a fixed random seed.')
        st.write('Poisson regression estimates demand response to net/list price ratio, controlling for product, customer segment and time. Full-sample inference uses customer-clustered standard errors. Holdout training ends September 2025 and tests October–December 2025.')
        st.write('Experiment analysis uses customer-clustered OLS and a binomial sample-ratio check. Simulations keep unit cost constant and reject proposed prices outside cost/list boundaries.')
        st.write('Limitations: synthetic data, fixed demand elasticity, omitted market dynamics and potential experiment imbalance. No production pricing, Snowflake or Power BI integration is claimed.')
    checks={'Quote IDs unique':q.quote_id.is_unique,'Positive net prices':bool((q.net_price_unit_inr>0).all()),'Revenue reconciliation':bool(np.allclose(q.net_sales_inr-q.cogs_inr,q.gross_profit_inr,atol=.05,rtol=0)),'Price waterfall reconciles':bool(np.allclose(q.list_price_unit_inr-q.discount_unit_inr-q.rebate_unit_inr,q.net_price_unit_inr,atol=.05,rtol=0))}
    st.dataframe(pd.DataFrame({'Check':list(checks),'Passed':list(checks.values())}),hide_index=True)
