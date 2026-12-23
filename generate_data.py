"""Revora Phase 1: deterministic, fictional robotics pricing data."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
products = pd.DataFrame([
 ('R001','Arc welding robot','Welding',4200000,2500000,180000, -1.15),
 ('R002','Compact welding robot','Welding',2800000,1640000,110000, -1.35),
 ('R003','Collaborative robot 5 kg','Cobots',1600000,900000,65000, -1.65),
 ('R004','Collaborative robot 12 kg','Cobots',2400000,1350000,90000, -1.55),
 ('R005','Palletizing robot','Material handling',3600000,2110000,135000, -1.20),
 ('R006','Heavy payload robot','Material handling',5500000,3400000,210000, -0.95),
 ('R007','SCARA assembly robot','Assembly',1200000,650000,50000, -1.80),
 ('R008','High precision assembly robot','Assembly',2100000,1200000,75000, -1.45),
 ('R009','Delta picking robot','Picking',1850000,1030000,70000, -1.60),
 ('R010','Vision guided picking cell','Picking',3200000,1910000,120000, -1.25),
 ('R011','Robot controller','Accessories',420000,210000,20000, -1.90),
 ('R012','Safety integration kit','Accessories',280000,135000,12000, -1.75),
],columns=['product_id','product_name','family','base_list_price_inr','base_transfer_price_inr','base_delivery_cost_inr','simulation_elasticity'])
segments = ['Enterprise','Mid-market','SME','Integrator']
regions = ['North','South','West','East']
industries = ['Automotive','Electronics','Food and beverage','Industrial manufacturing','Logistics']
customers = pd.DataFrame({'customer_id':[f'C{i:03}' for i in range(1,181)],'segment':rng.choice(segments,180,p=[.23,.32,.30,.15]),'region':rng.choice(regions,180,p=[.25,.35,.30,.10]),'industry':rng.choice(industries,180),'account_age_years':rng.integers(1,11,180)})
months = pd.date_range('2024-01-01','2025-12-01',freq='MS')
rows=[]
seg_discount={'Enterprise':.13,'Mid-market':.08,'SME':.04,'Integrator':.16}
seg_rebate={'Enterprise':.025,'Mid-market':.01,'SME':0,'Integrator':.02}
seg_demand={'Enterprise':2.1,'Mid-market':1.3,'SME':.75,'Integrator':1.7}
for m,month in enumerate(months):
    for _ in range(240):
        p=products.iloc[rng.integers(len(products))]; c=customers.iloc[rng.integers(len(customers))]
        seg=c.segment
        list_price=round(p.base_list_price_inr*(1.035 if m>=12 else 1))
        # Random quote-level discount variation within product and customer segment.
        baseline=np.clip(seg_discount[seg]+rng.normal(0,.035),0,.24)
        in_test=rng.random()<.30
        arm=rng.choice(['Control','Treatment']) if in_test else 'Not enrolled'
        discount=np.clip(baseline+(.035 if arm=='Treatment' else 0),0,.29)
        discount=round(float(discount),4)
        invoice=round(list_price*(1-discount),2)
        rebate_pct=seg_rebate[seg]
        rebate=round(invoice*rebate_pct,2)
        net=round(invoice-rebate,2)
        transfer=round(p.base_transfer_price_inr*(1+.018*(m>=12))*rng.uniform(.975,1.025),2)
        delivery=round(p.base_delivery_cost_inr*rng.uniform(.85,1.15),2)
        cogs=round(transfer+delivery,2)
        season=1+.13*np.sin(2*np.pi*m/12)+(.20 if month.month in [3,12] else 0)
        ref_price=list_price*(1-seg_discount[seg])*(1-rebate_pct)
        expected=seg_demand[seg]*season*(net/ref_price)**p.simulation_elasticity
        units=int(rng.poisson(expected))
        quote_id=f'Q{len(rows)+1:06}'
        rows.append((quote_id,(month+pd.Timedelta(days=int(rng.integers(0,month.days_in_month)))).date().isoformat(),p.product_id,c.customer_id,'EXP01' if in_test else '',arm,list_price,discount,round(list_price-invoice,2),invoice,rebate_pct,rebate,net,transfer,delivery,cogs,units,int(units>0),round(net*units,2),round(cogs*units,2),round((net-cogs)*units,2)))
cols=['quote_id','quote_date','product_id','customer_id','experiment_id','experiment_arm','list_price_unit_inr','discount_rate','discount_unit_inr','invoice_price_unit_inr','rebate_rate','rebate_unit_inr','net_price_unit_inr','transfer_price_unit_inr','delivery_cost_unit_inr','cogs_unit_inr','units_ordered','converted','net_sales_inr','cogs_inr','gross_profit_inr']
quotes=pd.DataFrame(rows,columns=cols).sort_values(['quote_date','quote_id']).reset_index(drop=True)
sales=quotes.loc[quotes.converted.eq(1)].copy(); sales.insert(0,'order_line_id',[f'O{i:06}' for i in range(1,len(sales)+1)])
products.drop(columns='simulation_elasticity').to_csv(OUT/'products.csv',index=False)
customers.to_csv(OUT/'customers.csv',index=False)
quotes.to_csv(OUT/'quotes.csv',index=False)
sales.to_csv(OUT/'sales.csv',index=False)
# Validation checks: do not treat simulator truth as an observed feature.
assert quotes.quote_id.is_unique and customers.customer_id.is_unique and products.product_id.is_unique
assert quotes.product_id.isin(products.product_id).all() and quotes.customer_id.isin(customers.customer_id).all()
assert np.allclose(quotes.list_price_unit_inr-quotes.discount_unit_inr-quotes.rebate_unit_inr,quotes.net_price_unit_inr,atol=.011,rtol=0)
assert np.allclose(quotes.net_sales_inr-quotes.cogs_inr,quotes.gross_profit_inr,atol=.011,rtol=0)
assert np.allclose(quotes.net_price_unit_inr*quotes.units_ordered,quotes.net_sales_inr,atol=.011,rtol=0)
assert (quotes.units_ordered>=0).all() and (quotes.converted==quotes.units_ordered.gt(0)).all()
assert (quotes.net_price_unit_inr<=quotes.list_price_unit_inr).all()
assert quotes.loc[quotes.experiment_arm.eq('Not enrolled'),'experiment_id'].eq('').all()
assert len(sales)==quotes.converted.sum()
print(f'Products: {len(products)}; customers: {len(customers)}; quotes: {len(quotes)}; converted order lines: {len(sales)}')
print(quotes.experiment_arm.value_counts().to_string())
print(f'Net sales INR: {quotes.net_sales_inr.sum():,.2f}; Gross margin: {quotes.gross_profit_inr.sum()/quotes.net_sales_inr.sum():.2%}')
print('Validation checks passed.')
