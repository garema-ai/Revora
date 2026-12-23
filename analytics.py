from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import binomtest
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' if (ROOT / 'data' / 'quotes.csv').is_file() else ROOT
CR = 10_000_000
BANDS = ['Below 5%', '5-10%', '10-15%', '15%+']
FORMULA = 'units_ordered ~ log_price_ratio + C(product_id) + C(segment) + C(month)'

def load_data():
    import duckdb
    with duckdb.connect() as con:
        for name in ('products','customers','quotes','sales'):
            con.execute(f'CREATE TABLE {name} AS SELECT * FROM read_csv_auto(?)', [str(DATA / f'{name}.csv')])
        return con.sql('''SELECT q.*, c.segment,c.region,c.industry,p.product_name,p.family FROM quotes q JOIN customers c USING(customer_id) JOIN products p USING(product_id) ORDER BY quote_date,quote_id''').df()

def prepare(q):
    q=q.copy()
    q['quote_date']=pd.to_datetime(q.quote_date)
    q['month']=q.quote_date.dt.month
    q['period']=q.quote_date.dt.strftime('%Y-%m')
    q['log_price_ratio']=np.log(q.net_price_unit_inr/q.list_price_unit_inr)
    return q

def fit_models(q):
    q=prepare(q)
    train=q[q.quote_date<'2025-10-01'].copy()
    test=q[q.quote_date>='2025-10-01'].copy()
    full=smf.glm('units_ordered ~ log_price_ratio + C(product_id) + C(segment) + C(period)',data=q,family=sm.families.Poisson()).fit(cov_type='cluster',cov_kwds={'groups':q.customer_id})
    model=smf.glm(FORMULA,data=train,family=sm.families.Poisson()).fit()
    test['expected_units']=model.predict(test)
    baseline=np.full(len(test),train.units_ordered.mean())
    mae=mean_absolute_error(test.units_ordered,test.expected_units)
    base_mae=mean_absolute_error(test.units_ordered,baseline)
    return full,model,test,{'train':len(train),'test':len(test),'mae':mae,'base_mae':base_mae,'improvement':100*(1-mae/base_mae),'deviance':mean_poisson_deviance(test.units_ordered,test.expected_units),'actual_units':test.units_ordered.sum(),'predicted_units':test.expected_units.sum()}

def kpis(q):
    sales=q.net_sales_inr.sum(); profit=q.gross_profit_inr.sum()
    listed=(q.list_price_unit_inr*q.units_ordered).sum()
    return {'sales':sales/CR,'profit':profit/CR,'margin':100*profit/sales if sales else np.nan,'realization':100*sales/listed if listed else np.nan,'conversion':100*q.converted.mean()}

def discount_table(q):
    d=q.assign(band=pd.cut(q.discount_rate,[-np.inf,.05,.10,.15,np.inf],right=False,labels=BANDS))
    g=d.groupby('band',observed=True).agg(quotes=('quote_id','size'),conversion=('converted','mean'),revenue=('net_sales_inr','sum'),profit=('gross_profit_inr','sum'))
    g['Conversion']=100*g.conversion; g['Margin']=100*g.profit/g.revenue.replace(0,np.nan)
    return g.reset_index()

def segment_table(q):
    g=q.groupby('segment').agg(Revenue=('net_sales_inr','sum'),Profit=('gross_profit_inr','sum'),Quotes=('quote_id','size'))
    g['Margin']=100*g.Profit/g.Revenue.replace(0,np.nan)
    g[['Revenue','Profit']]/=CR
    return g.sort_values('Margin',ascending=False).reset_index()

def experiment(q):
    d=q[q.experiment_id.eq('EXP01') & q.experiment_arm.isin(['Control','Treatment'])].copy()
    d['treatment']=d.experiment_arm.eq('Treatment').astype(int)
    g=d.groupby('experiment_arm').agg(Quotes=('quote_id','size'),Conversion=('converted','mean'),Discount=('discount_rate','mean'),Revenue=('net_sales_inr','sum'),Profit=('gross_profit_inr','sum'),Profit_per_quote=('gross_profit_inr','mean'))
    g['Margin']=100*g.Profit/g.Revenue; g[['Conversion','Discount']]*=100
    g[['Revenue','Profit']]/=CR
    rows=[]
    for metric,scale in [('converted',100),('gross_profit_inr',1)]:
        m=smf.ols(f'{metric} ~ treatment',data=d).fit(cov_type='cluster',cov_kwds={'groups':d.customer_id})
        ci=m.conf_int().loc['treatment']*scale
        rows.append({'Metric':'Conversion (pp)' if scale==100 else 'Profit per quote (INR)','Effect':m.params['treatment']*scale,'CI lower':ci.iloc[0],'CI upper':ci.iloc[1],'p-value':m.pvalues['treatment']})
    srm=binomtest(int(g.loc['Control','Quotes']),len(d),.5).pvalue
    return g.reset_index(),pd.DataFrame(rows),srm,int((d.groupby('customer_id').experiment_arm.nunique()>1).sum())

def scenario(test,beta,change):
    p=test.net_price_unit_inr; c=test.cogs_unit_inr; listed=test.list_price_unit_inr
    proposed=p*(1+change/100)
    feasible=(proposed>=c)&(proposed<=listed)
    new=proposed.where(feasible,p)
    units=test.expected_units*(new/p)**beta
    revenue=(new*units).sum(); profit=((new-c)*units).sum()
    return {'Price Change (%)':change,'Expected Units':units.sum(),'Revenue (Cr)':revenue/CR,'Gross Profit (Cr)':profit/CR,'Gross Margin (%)':100*profit/revenue,'Adjusted Quotes':int((new!=p).sum()),'Blocked Quotes':int((~feasible).sum())}
