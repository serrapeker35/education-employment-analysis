"""Reproduce the report's numerical analyses from the cleaned tables.
This supplement reimplements the published analysis; it does not claim to be the original report notebook.
Run Week12_Final.py first; all results are saved in report_results/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
# OLS with explicit design matrix. The optional clustered covariance uses CR1.
def ols(d, predictors, *, year_effects=False, cluster=None):
    names=['Intercept']+predictors
    X=np.column_stack([np.ones(len(d))]+[d[x].to_numpy() for x in predictors])
    if year_effects:
        for year in sorted(d.Year.unique())[1:]:
            X=np.column_stack([X,(d.Year==year).astype(int)]); names.append(f'Year_{year}')
    y=d.Employment_Rate.to_numpy(); n,k=X.shape
    beta=np.linalg.lstsq(X,y,rcond=None)[0]; fitted=X@beta; e=y-fitted
    inv=np.linalg.pinv(X.T@X)
    if cluster is None:
        cov=inv*(e@e)/(n-k); df=n-k
    else:
        groups=d[cluster].to_numpy(); ug=np.unique(groups); G=len(ug)
        scores=np.stack([X[groups==g].T@e[groups==g] for g in ug])
        cov=(G/(G-1))*((n-1)/(n-k))*inv@(scores.T@scores)@inv; df=G-1
    se=np.sqrt(np.diag(cov)); p=2*stats.t.sf(np.abs(beta/se),df); crit=stats.t.ppf(.975,df)
    from types import SimpleNamespace
    return SimpleNamespace(params=pd.Series(beta,index=names),bse=pd.Series(se,index=names),pvalues=pd.Series(p,index=names),conf_int=lambda: pd.DataFrame({0:beta-crit*se,1:beta+crit*se},index=names),rsquared=1-(e@e)/np.sum((y-y.mean())**2),predict=lambda _:fitted)

from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'processed_data'
OUT=ROOT/'report_results'; OUT.mkdir(exist_ok=True)
def load(name): return pd.read_csv(DATA/(name+'.csv'))
# Provincial higher education share is a percentage of all people in D1, including Unknown.
ed=load('D1_education_provincial').query("Gender == 'Total' and Education_Group == 'Higher Education'")
prov=load('D4_provincial_employment').merge(ed[['Province','Year','Education_Share']],on=['Province','Year'],validate='one_to_one').rename(columns={'Education_Share':'Higher_Education_Share'})
assert len(prov)==324 and not prov.isna().any().any()
annual=[]
for year,d in prov.groupby('Year'):
    m=ols(d,['Higher_Education_Share'])
    p=m.predict(d)
    annual.append({'Year':year,'Pearson_r':d.Employment_Rate.corr(d.Higher_Education_Share),'Intercept':m.params['Intercept'],'Slope':m.params['Higher_Education_Share'],'R2':m.rsquared,'p_two_sided':m.pvalues['Higher_Education_Share'],'MAE_in_sample':mean_absolute_error(d.Employment_Rate,p),'MSE_in_sample':mean_squared_error(d.Employment_Rate,p),'RMSE_in_sample':np.sqrt(mean_squared_error(d.Employment_Rate,p))})
pd.DataFrame(annual).to_csv(OUT/'annual_regression.csv',index=False)
# Year fixed effects and clustered standard errors by province; use a directional test for H1.
pooled=[]
for name,d in [('Full dataset',prov),('Without caution flags',prov.query('Quality_Flag == 0'))]:
    m=ols(d,['Higher_Education_Share'],year_effects=True,cluster='Province')
    k='Higher_Education_Share'; lo,hi=m.conf_int().loc[k]
    pooled.append({'Model':name,'n':len(d),'Slope':m.params[k],'Clustered_SE':m.bse[k],'p_one_sided':m.pvalues[k]/2 if m.params[k]>0 else 1-m.pvalues[k]/2,'CI_lower':lo,'CI_upper':hi,'R2':m.rsquared})
pd.DataFrame(pooled).to_csv(OUT/'pooled_regression.csv',index=False)
# H2: average rates across years to give 26 matched regional pairs.
reg=load('D3_regional_labour'); p=reg.query("Gender in ['Female','Male']").groupby(['NUTS2','Gender']).Employment_Rate.mean().unstack(); gap=p.Male-p.Female
h2=stats.ttest_rel(p.Male,p.Female); ci=stats.t.interval(.95,len(gap)-1,loc=gap.mean(),scale=stats.sem(gap))
pd.DataFrame([{'n':len(gap),'Male':p.Male.mean(),'Female':p.Female.mean(),'Gap':gap.mean(),'t':h2.statistic,'p':h2.pvalue,'CI_lower':ci[0],'CI_upper':ci[1]}]).to_csv(OUT/'h2_paired_t.csv',index=False)
# H3: match education-specific gender gaps within each year, then run Friedman and a Monte Carlo permutation check.
nat=load('D2_national_labour'); g=nat.query("Gender in ['Male','Female']").pivot(index=['Year','Education'],columns='Gender',values='Employment_Rate'); gaps=(g.Male-g.Female).unstack(); f=stats.friedmanchisquare(*[gaps[c] for c in gaps]); rng=np.random.default_rng(2026)
# Ranking within each matched year permits permutations of education labels without changing the year.
ranks=np.array([stats.rankdata(r) for r in gaps.to_numpy()]); n,k=ranks.shape
q=lambda a:12/(n*k*(k+1))*np.square(a.sum(axis=0)).sum()-3*n*(k+1)
obs=q(ranks); perm=np.array([q(np.array([rng.permutation(row) for row in ranks])) for _ in range(9999)])
perm_p=(1+(perm>=obs-1e-12).sum())/(len(perm)+1)
pd.DataFrame({'Education':gaps.columns,'Mean_gap':gaps.mean().values}).to_csv(OUT/'h3_gender_gap.csv',index=False)
pd.DataFrame([{'Friedman_statistic':f.statistic,'Friedman_p':f.pvalue,'Permutation_p':perm_p,'Permutations':len(perm),'Seed':2026}]).to_csv(OUT/'h3_test.csv',index=False)
# H4: use Male as the reference. Region-clustered standard errors account for repeated region observations.
red=load('D1_education_regional'); he=red.query("Education_Group == 'Higher Education' and Gender in ['Male','Female']")
merged=reg.query("Gender in ['Male','Female']").merge(he[['NUTS2','Year','Gender','Education_Share']],on=['NUTS2','Year','Gender'],validate='one_to_one').rename(columns={'Education_Share':'Higher_Education_Share'})
merged['Female']=(merged.Gender=='Female').astype(int)
merged['Higher_Education_Share:Female']=merged.Higher_Education_Share*merged.Female
m=ols(merged,['Higher_Education_Share','Female','Higher_Education_Share:Female'],year_effects=True,cluster='NUTS2')
key='Higher_Education_Share:Female'; lo,hi=m.conf_int().loc[key]
pd.DataFrame([{'n':len(merged),'Male_slope':m.params['Higher_Education_Share'],'Female_slope':m.params['Higher_Education_Share']+m.params[key],'Interaction':m.params[key],'CI_lower':lo,'CI_upper':hi,'Interaction_p':m.pvalues[key],'R2':m.rsquared}]).to_csv(OUT/'h4_interaction.csv',index=False)
# Expected vs observed: region, year, gender. Normalize only the four known categories.
known=red.query("Education_Group != 'Unknown'").merge(nat[['Year','Education','Gender','Employment_Rate']].rename(columns={'Education':'Education_Group','Employment_Rate':'National_Rate'}),on=['Year','Gender','Education_Group'],validate='many_to_one')
keys=['NUTS2','Year','Gender']; assert known.groupby(keys).size().eq(4).all()
known['Weight']=known.Population/known.groupby(keys).Population.transform('sum'); known['Contribution']=known.Weight*known.National_Rate
expected=known.groupby(keys,as_index=False).Contribution.sum().rename(columns={'Contribution':'Expected'}).merge(reg[keys+['Employment_Rate']],on=keys,validate='one_to_one'); expected['Gap']=expected.Employment_Rate-expected.Expected; expected['Abs_Gap']=expected.Gap.abs()
expected.to_csv(OUT/'expected_observed.csv',index=False)
expected.groupby('Gender')[['Expected','Employment_Rate','Gap','Abs_Gap']].mean().to_csv(OUT/'expected_summary.csv')
print('Report tables saved in',OUT)
for f in sorted(OUT.glob('*.csv')):
 if f.name!='expected_observed.csv': print(f.name, '\n',pd.read_csv(f).to_string(index=False))
