"""Session-only input validation and modelling for Revora's custom workspace."""
import io
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

REQUIRED = ['quote_id','quote_date','product_id','customer_id','segment','family',
            'list_price_unit_inr','discount_rate','rebate_rate',
            'transfer_price_unit_inr','delivery_cost_unit_inr','units_ordered']
IDS = ['quote_id','product_id','customer_id','segment','family']
NUM = REQUIRED[6:]
MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 20000


def template_bytes(demo):
    # Complete, fictional sample in the exact upload format.
    return demo[REQUIRED].to_csv(index=False).encode('utf-8')


def load_custom_csv(payload):
    if len(payload) > MAX_BYTES:
        raise ValueError('CSV exceeds the 5 MB limit.')
    try:
        q = pd.read_csv(io.BytesIO(payload), dtype='string', nrows=MAX_ROWS+1,
                        keep_default_na=False, encoding='utf-8-sig')
    except (ValueError, UnicodeError, pd.errors.ParserError):
        raise ValueError('Upload a valid UTF-8 CSV with one header row.') from None
    if q.empty or len(q) > MAX_ROWS:
        raise ValueError('Use between 1 and 20,000 quote rows.')
    q.columns = q.columns.str.strip()
    if q.columns.duplicated().any():
        raise ValueError('Column names must be unique.')
    missing = [c for c in REQUIRED if c not in q.columns]
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(missing))
    q = q[REQUIRED].copy()
    for c in IDS:
        q[c] = q[c].str.strip()
        if q[c].eq('').any() or q[c].str.len().gt(120).any():
            raise ValueError(f'{c}: use nonblank identifiers of at most 120 characters.')
        # Prevent spreadsheet formula injection in exported grouping labels.
        if q[c].str.startswith(('=', '+', '-', '@', '\t', '\r')).any():
            raise ValueError(f'{c}: identifiers must not start with formula characters.')
        q[c] = q[c].astype(str)
    if not q.quote_id.is_unique:
        raise ValueError('quote_id must be unique: one row per quotation.')
    q['quote_date'] = pd.to_datetime(q.quote_date, format='%Y-%m-%d', errors='coerce')
    if q.quote_date.isna().any():
        raise ValueError('quote_date must contain valid YYYY-MM-DD dates.')
    for c in NUM:
        v = pd.to_numeric(q[c], errors='coerce').astype(float)
        if not np.isfinite(v).all() or (v.abs() > 1e12).any():
            raise ValueError(f'{c}: use finite numeric values within 1 trillion in magnitude.')
        q[c] = v
    if (q.list_price_unit_inr <= 0).any():
        raise ValueError('List prices must be positive.')
    for c in ['discount_rate','rebate_rate']:
        if ((q[c] < 0) | (q[c] >= 1)).any():
            raise ValueError(f'{c}: use decimals from 0 to less than 1 (e.g. 0.10 for 10%).')
    if (q[['transfer_price_unit_inr','delivery_cost_unit_inr','units_ordered']] < 0).any().any():
        raise ValueError('Costs and units must be nonnegative.')
    if (q.units_ordered % 1 != 0).any() or (q.units_ordered > 1e6).any():
        raise ValueError('units_ordered must be a whole number between 0 and 1,000,000.')
    q['units_ordered'] = q.units_ordered.astype('int64')
    # Apply the same waterfall convention as Revora's synthetic generator.
    q['discount_unit_inr'] = (q.list_price_unit_inr * q.discount_rate).round(2)
    q['invoice_price_unit_inr'] = (q.list_price_unit_inr-q.discount_unit_inr).round(2)
    q['rebate_unit_inr'] = (q.invoice_price_unit_inr*q.rebate_rate).round(2)
    q['net_price_unit_inr'] = (q.invoice_price_unit_inr-q.rebate_unit_inr).round(2)
    if (q.net_price_unit_inr <= 0).any():
        raise ValueError('Net prices must remain positive after discounts and rebates.')
    q['cogs_unit_inr'] = (q.transfer_price_unit_inr+q.delivery_cost_unit_inr).round(2)
    q['converted'] = (q.units_ordered > 0).astype(int)
    q['net_sales_inr'] = (q.net_price_unit_inr*q.units_ordered).round(2)
    q['cogs_inr'] = (q.cogs_unit_inr*q.units_ordered).round(2)
    q['gross_profit_inr'] = (q.net_sales_inr-q.cogs_inr).round(2)
    q['month'] = q.quote_date.dt.month
    q['period'] = q.quote_date.dt.strftime('%Y-%m')
    q['log_price_ratio'] = np.log(q.net_price_unit_inr/q.list_price_unit_inr)
    return q.sort_values(['quote_date','quote_id']).reset_index(drop=True)


def fit_custom_models(q):
    """Conservative screening and chronological validation for custom quotes."""
    if len(q)<100 or q.customer_id.nunique()<20 or q.quote_date.nunique()<10:
        raise ValueError('Modeling requires at least 100 quotes, 20 customers and 10 distinct dates.')
    if q.product_id.nunique()>50 or q.segment.nunique()>20:
        raise ValueError('For this prototype, use at most 50 products and 20 segments for modeling.')
    if q.converted.nunique()<2:
        raise ValueError('Include both successful and unsuccessful quotes (zero units).')
    dates = sorted(q.quote_date.unique())
    cutoff = dates[int(len(dates)*.8)]
    train=q[q.quote_date<cutoff].copy(); test=q[q.quote_date>=cutoff].copy()
    if len(train)<80 or len(test)<20 or train.customer_id.nunique()<15 or train.converted.nunique()<2:
        raise ValueError('Insufficient training or holdout observations after chronological splitting.')
    for c in ['product_id','segment']:
        if not set(test[c]).issubset(set(train[c])):
            raise ValueError('Holdout contains a product or segment absent from training; more history is needed.')
    if train.log_price_ratio.std()<.005 or train.units_ordered.sum()==0:
        raise ValueError('Insufficient relative price or demand variation to estimate elasticity.')
    formula='units_ordered ~ log_price_ratio + C(product_id) + C(segment)'
    try:
        full_spec=smf.glm(formula,data=q,family=sm.families.Poisson())
        train_spec=smf.glm(formula,data=train,family=sm.families.Poisson())
        for spec in [full_spec,train_spec]:
            if np.linalg.matrix_rank(spec.exog)<spec.exog.shape[1] or spec.exog.shape[0]<5*spec.exog.shape[1]:
                raise ValueError('Model design is rank deficient or too sparse; more varied observations are needed.')
        full=full_spec.fit(cov_type='cluster',cov_kwds={'groups':q.customer_id})
        model=train_spec.fit()
        test['expected_units']=model.predict(test)
        if not full.converged or not model.converged or not np.isfinite(full.conf_int()).all().all() or not np.isfinite(test.expected_units).all() or (test.expected_units<=0).any():
            raise ValueError('Model failed stability checks.')
        mae=mean_absolute_error(test.units_ordered,test.expected_units)
        base=mean_absolute_error(test.units_ordered,np.full(len(test),train.units_ordered.mean()))
        return full,model,test,{'train':len(train),'test':len(test),'mae':mae,'base_mae':base,'improvement':100*(1-mae/base) if base else np.nan,'deviance':mean_poisson_deviance(test.units_ordered,test.expected_units),'actual_units':test.units_ordered.sum(),'predicted_units':test.expected_units.sum(),'cutoff':pd.Timestamp(cutoff).strftime('%Y-%m-%d')}
    except ValueError:
        raise
    except Exception:
        raise ValueError('Model estimation failed. Check the data or provide more observations.') from None
