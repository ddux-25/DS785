#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DS785: 
Predicting Hypertension Status Using Mental and Behavioral Health Indicators
Dayna Dux
"""
######################################
######################################
# Data Cleaning
######################################
######################################


######################################
# Load libraries and data
######################################
import pandas as pd
import numpy as np
import sklearn
import xgboost
from matplotlib import pyplot as plt
import matplotlib.ticker as mticker
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import math
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score,accuracy_score, make_scorer
from sklearn.model_selection import cross_val_predict
from xgboost import XGBClassifier
import joblib


    
#load in csv from home directory
df = pd.read_csv('nhis_2023_dataset.csv')

#convert AGE to numeric
df['AGE'] = pd.to_numeric(df['AGE'], errors='coerce')

#filter to rows where AGE >= 18 to create adult dataset since rows <18 did not have target variable
df_adult = df[df['AGE'] >= 18]

#remove any rows where target variable (hypertension status) is not known
df_adult = df_adult[df_adult['HYPERTENYR'].isin([1, 2])]


######################################
# Removing Columns due to missing data
######################################

#remove adminstrative/ID columns that will not be used 
df_adult = df_adult.iloc[:, df_adult.columns.get_loc('NHISPID'):]
df_adult = df_adult.drop(['HHX', 'SAMPWEIGHT', 'CPI2009', 'ASTATFLG', 'CSTATFLG'], axis=1, errors='ignore')


# none of the null values are being treated as null so need to reference data dictionary (downloaded from IPUMS website) to convert certain values to null
print(df_adult.describe())

#values that should be treated as missing vary by column
#create a function that can take in a dataframe and a dictionary with the column names and values that should be null

def func_nulls(df, null_dict):
    df = df.copy()
    for col, null_values in null_dict.items():
        if col in df.columns:
            df[col] = df[col].replace(null_values, np.nan)
        else:
            print(f"'{col}' not in df")
    return df

#check data types to know to list null values as numeric or string
print(df_adult.dtypes)

#create the dictionary with columns as keys and values that should be null
null_nhis = {
    'AGE': [997,998,999],
    'SEX': [7,8,9],
    'SEXORIEN': [0,5,7,8],
    'MARSTCUR': [0, 9],
    'MARSTLEG': [0,99],
    'PAR1MARCUR': [0, 9],
    'PAR2MARCUR': [0, 9],
    'PAR1MARLEG': [0,99],
    'PAR2MARLEG': [0,99],
    'MARRIEDEV': [0,7,8,9],
    'SPOUSESEX': [0,7,8,9],
    'SPOUSAGE': [0,97,98,99],
    'PRTNRSEX': [0,7,8,9],
    'PRTNRAGE': [0,97,98,99],
    'RACENEW': [997,998,999],
    'HISPETH': [90,91,92,93,99],
    'HISPRACE': [97,98,99],
    'YRSINUSG': [0,7,8,9],
    'HISPYN': [7,8,9],
    'SASPPHISP': [0,7,8,9],
    'SAMEHISPCP': [0,9],
    'SAMEHISPP': [0,9],
    'USBORN': [96,97,98,99],
    'CITIZEN': [7,8,9],
    'SASPPRACE': [0,9],
    'SAMERACECP': [0,9],
    'SAMERACEP': [0,9],
    'EDUC': [0,996,997,998,999], 
    'OWNERSHIP': [0,97,98,99],
    'LOWRENT': [0,7,8,9],
    'HOUYRSLIV': [0,7,8,9],
    'HOUSCOSTS1Y': [0,7,8,9],
    'HYPERTENYR': [0,7,8,9],
    'YDELAYMENTAL': [0,7,8,9],
    'DPCOUNSEL': [0,7,8,9],
    'MHRX': [0,7,8,9],
    'ANXIETYEV': [0,7,8,9],
    'WORFREQ': [0,7,8,9],
    'WORRX': [0,7,8,9],
    'WORFEELEVL': [0,7,8,9],
    'GADANX': [6,7,8,9],
    'GADWORCTRL': [6,7,8,9],
    'GADSCREEN': [8,9],    
    'DEPFREQ': [0,7,8,9],
    'DEPRX': [0,7,8,9],
    'DEPFEELEVL': [0,7,8,9],
    'PHQSCREEN': [8,9],  
    'PHQINTR': [6,7,8,9],
    'PHQDEP': [6,7,8,9],
    'SAWMENT': [0,7,8,9],
    'SUPPORTCOMM': [0,7,8,9],
    'SATISFIED': [0,97,98,99],
    'VOLWORKYR': [0,7,8,9], 
    'VOLOTHER': [0,7,8,9], 
    'CIVMTG': [0,7,8,9], 
    'CIVVOTE': [0,7,8,9], 
    'DISRESPCT': [0,7,8,9], 
    'DISSERV': [0,7,8,9], 
    'DISSMART': [0,7,8,9], 
    'DISFEAR': [0,7,8,9], 
    'DISTHREAT': [0,7,8,9], 
    'VIGINSULT': [0,7,8,9], 
    'VIGAPPEAR': [0,7,8,9], 
    'VIGSAY': [0,7,8,9], 
    'VIGAVOID': [0,7,8,9], 
    'VIOLENEV': [0,7,8,9], 
    'JAILEV': [0,7,8,9], 
    'MENTDEPEV': [0,7,8,9], 
    'ALCDRUGEV': [0,7,8,9], 
    'ADLTPUTDOWN': [0,7,8,9], 
    'UNFAIRRACE': [0,7,8,9], 
    'BASENEED': [0,7,8,9]
}

#use function based on values in dictionary
df_adult_clean = func_nulls(df_adult, null_nhis)
print(df_adult_clean)

#print columns where all values are null
all_null_cols = df_adult_clean.columns[df_adult_clean.isnull().all()]
print(all_null_cols.tolist())

#remove columns that are not populated
df_adult_clean = df_adult_clean.drop(all_null_cols.tolist() ,
                         axis=1, errors='ignore')

# output the percentage of nulls per column
null_percent = df_adult_clean.isnull().mean() * 100
null_percent.sort_values(ascending=False)

#keep columns with null <25%
col_threshold = 0.25
df_adult_clean = df_adult_clean.loc[:, df_adult_clean.isnull().mean() < col_threshold]

### 
#More columns were removed after initial data cleaning
###
#I noticed there are two columns (MHRX and VOLOTHER) that have ~24% null and all other columns with nulls have <5%
# MHRX is related to medication use. There are two other medication related questions in the dataset and therefore MHRX will also be removed
#VOLOTHER is redunant with VOLOWRKYR and therefore will be removed
df_adult_clean = df_adult_clean.drop(['MHRX', 'VOLOTHER'] ,
                         axis=1, errors='ignore')

# there were several race/ethnicity columns (RACENEW, HISPETH, HISPRACE, HISPYN, USBORN, CITIZEN) but only two columns don't have any null values (HISPRACE and HISPYN)
#to remove redunancy, only HISPRACE will be kept in the dataset for race/ethnicity columns because it contains both race and ethnicity information
#the CITIZEN column will be removed because it is highly correlated to USBORN and citizenship is not consistently tracked in health care system records

df_adult_clean = df_adult_clean.drop(['RACENEW', 'HISPETH', 'HISPYN', 'CITIZEN'] ,
                         axis=1, errors='ignore')

#there are two columsn related to marriage status: MARSTCUR and MARSTLEG. 
#THe columns are very similar but MARSTCUR has one less null row. Therefore, MARSTLEG will be removed
df_adult_clean = df_adult_clean.drop(['MARSTLEG'] ,
                         axis=1, errors='ignore')



######################################
# Removing Rows due to missing data
######################################
print(df_adult_clean.dtypes)

#look at rows where more than 25% of columns are null
row_threshold = 0.25

#find fraction of nulls per row
row_null_fraction = df_adult_clean.isnull().mean(axis=1)

#filter rows over threshold 
df_adult_clean = df_adult_clean[row_null_fraction < row_threshold]

#look of shape of final dataset
df_adult_clean.shape
# 9197 rows and 39 columns (included 1 unique identifier for now)


######################################
# Imputation of nulls
######################################
#create function to impute nulls with mode because all variables are categorical (even when represented by numeric value)
def func_imputation(df):
    df_imputed = df.copy()
    for col in df_imputed.columns:
        if df_imputed[col].isnull().any():
            df_imputed[col].fillna(df_imputed[col].mode()[0], inplace=True)
    return df_imputed

#run function on df_adult_clean
df_imputed = func_imputation(df_adult_clean)

#check that no nulls remain
df_imputed.isnull().sum()

######################################
# Create new columns
######################################

#recode target variable so it is binary
df_imputed['HYPERTENYR'] = df_imputed['HYPERTENYR'].replace({1: 0, 2: 1})
df_imputed['HYPERTENYR'].value_counts()

#create function for age groups
def func_age_group(age):
    if age < 25:
        return '18-24'
    elif 25 <= age <= 34:
        return '25-34'
    elif 35 <= age <= 44:
        return '35-44'
    elif 45 <= age <= 54:
        return '45-54'
    elif 55 <= age <= 64:
        return '55-64'
    elif 65 <= age <= 74:
        return '65-74'
    elif 75 <= age <= 84:
        return '75-84'
    else:
        return '85+'

#apply function to AGE field to create new column
df_imputed['AGE_GRPS'] = df_imputed['AGE'].apply(func_age_group)

#validate against AGE column
age_check = pd.crosstab(df_imputed['AGE_GRPS'], df_imputed['AGE'])

print(age_check)
df_imputed['AGE_GRPS'].value_counts().sort_index()


#create function for education groups
# check which values are includedin data set
df_imputed['EDUC'].value_counts().sort_index()

def func_education_group(educ):
    if educ <200:
        return 'Less than high school'
    elif 200 <= educ <= 299:
        return 'High school graduate or GED'
    elif 300 <= educ <= 399:
        return 'Some college'
    elif 400 <= educ <= 499:
        return "Bachelor's degree"
    else:
        return 'Graduate or professional degree'
    
#apply function to EDUC field to create new column
df_imputed['EDUC_GRPS'] = df_imputed['EDUC'].apply(func_education_group)

#validate against EDUC column
educ_check = pd.crosstab(df_imputed['EDUC_GRPS'], df_imputed['EDUC'])

print(educ_check)
df_imputed['EDUC_GRPS'].value_counts(dropna=False).sort_index()

#create function marriage status groups
#MARSTCUR
df_imputed['MARSTCUR'].value_counts().sort_index()

def func_marriage_group(mar):
    if mar <4:
        return 'Married'
    else:
        return 'Not married'
    
#apply function to field to create new column
df_imputed['MARSTCUR_GRPS'] = df_imputed['MARSTCUR'].apply(func_marriage_group)

#validate against original column
MARSTCUR_check = pd.crosstab(df_imputed['MARSTCUR_GRPS'], df_imputed['MARSTCUR'])

print(MARSTCUR_check)
df_imputed['MARSTCUR_GRPS'].value_counts(dropna=False).sort_index()

#create function for if FAMSIZECAT includes kids
#FAMSIZECAT
df_imputed['FAMSIZECAT'].value_counts().sort_index()

def func_fam_group(fam_size):
    if int(str(fam_size)[1]) >0:
        return 'Has children'
    else:
        return 'No children'
    
#apply function to field to create new column
df_imputed['FAMSIZECAT_GRPS'] = df_imputed['FAMSIZECAT'].apply(func_fam_group)

#validate against original column
FAMSIZECAT_check = pd.crosstab(df_imputed['FAMSIZECAT_GRPS'], df_imputed['FAMSIZECAT'])

print(FAMSIZECAT_check)
df_imputed['FAMSIZECAT_GRPS'].value_counts(dropna=False).sort_index()

#create function for making OWNERSHIP into binary variable of owned versus not owned
#OWNERSHIP
df_imputed['OWNERSHIP'].value_counts().sort_index()

def func_own_group(own):
    if own == 10:
        return 'Owns home'
    else:
        return 'Does not own home'
    
#apply function to field to create new column
df_imputed['OWNERSHIP_GRPS'] = df_imputed['OWNERSHIP'].apply(func_own_group)

#validate against original column
OWNERSHIP_check = pd.crosstab(df_imputed['OWNERSHIP_GRPS'], df_imputed['OWNERSHIP'])

print(OWNERSHIP_check)
df_imputed['OWNERSHIP_GRPS'].value_counts(dropna=False).sort_index()

#remove original columns
df_imputed = df_imputed.drop(['AGE', 'EDUC', 'MARSTCUR', 'FAMSIZECAT', 'OWNERSHIP'] ,
                         axis=1, errors='ignore')


######################################
# One-hot encoding
######################################
# every column that is not the unique identifier or the target variable (HYPERTENYR) needs to be one-hot encoded
to_one_hot = df_imputed.columns.difference(['NHISPID', 'HYPERTENYR']).tolist()

#update datatype to remove decimal for one-hot encoding column names
float_cols = df_imputed.select_dtypes(include='float').columns
df_imputed[float_cols] = df_imputed[float_cols].astype(int)

#create final, clean dataset with one-hot encoded columns
df_final = pd.get_dummies(df_imputed, columns = to_one_hot, drop_first=False, dtype=int)

#drop ID now
df_final.drop("NHISPID", axis=1, inplace=True)
######################################
######################################
# Exploratory Data Analysis
######################################
######################################

######################################
# Demographics columns descriptive statistics
######################################
# for visualization purposes, i will use df_imputed

#######
# Hypertension Status
#######
#recode HYPERTENYR values for readability/labels in graphs
df_imputed['HYPERTENYR_label'] = df_imputed['HYPERTENYR'].replace({0: 'No HTN', 1: 'HTN'})

#use counts to calculate percentages
htn_counts = df_imputed['HYPERTENYR_label'].value_counts().reindex(['HTN', 'No HTN'])
htn_percent = (htn_counts / len(df_imputed)) * 100

#create df with percentages
htn_summary = pd.DataFrame({
    'Category': ['Hypertension Status'],
    'HTN': [htn_percent['HTN']],
    'No HTN': [htn_percent['No HTN']]
})

# set colors that go with presentation
pres_colors = ['#B01513', '#A6A6A6']

#create bar chart
ax = htn_summary.plot(
    kind='barh',
    stacked=True,
    color=pres_colors,
    figsize=(7, 3.5)
)

#add title/labels
plt.title('Figure 1: Overall Hypertension Status (% of Adults)', fontsize=14, fontweight='bold')
plt.xlabel('% of Adults', fontsize=12)
plt.ylabel('')
plt.legend(title='Hypertension Status', loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2)

#add labels on the bars
htn_value = htn_percent['HTN']
no_htn_value = htn_percent['No HTN']
htn_count = htn_counts['HTN']
no_htn_count = htn_counts['No HTN']
ax.text(htn_value / 2, 0, f"{htn_value:.1f}%\n(n={htn_count:,})", 
        ha='center', va='center', color='white', fontweight='bold')
ax.text(htn_value + (no_htn_value / 2), 0, f"{no_htn_value:.1f}%\n(n={no_htn_count:,})", 
        ha='center', va='center', color='black', fontweight='bold')

#clean up axes
plt.xlim(0, 100)
plt.xticks(range(0, 101, 20))
plt.yticks([])
plt.tight_layout()
plt.show()

#######
# Age
#######
#create crosstab and reorder
age_htn_counts = pd.crosstab(df_imputed['AGE_GRPS'], df_imputed['HYPERTENYR_label'])
age_htn_counts = age_htn_counts[['HTN', 'No HTN']]

# set colors that go with presentation
pres_colors = ['#B01513', '#A6A6A6']  

#comparative bar chart
ax = age_htn_counts.plot(
    kind='bar',
    stacked=True,
    figsize=(8,5),
    color=pres_colors
)

# set labels and formatting
plt.title('Hypertension Status by Age Group', fontsize=14, fontweight='bold')
plt.xlabel('Age Group', fontsize=12)
plt.ylabel('# of Adults', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Hypertension Status')

ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: format(int(x), ',')))

plt.tight_layout()
plt.show()

df_imputed['AGE_GRPS'].value_counts(normalize=True).sort_index() * 100
#######
# Education
#######
#create crosstab and reorder
educ_htn_counts = pd.crosstab(df_imputed['EDUC_GRPS'], df_imputed['HYPERTENYR_label'])
educ_htn_counts = educ_htn_counts[['HTN', 'No HTN']]

xlabel_order = [
    'Less than high school',
    'High school graduate or GED',
    'Some college',
    "Bachelor's degree",
    'Graduate or professional degree'
]

educ_htn_counts = educ_htn_counts.reindex(xlabel_order)

# set colors that go with presentation
pres_colors = ['#B01513', '#A6A6A6'] 

#comparative bar chart
ax = educ_htn_counts.plot(
    kind='bar',
    stacked=True,
    figsize=(8,5),
    color=pres_colors
)

# set labels and formatting
plt.title('Hypertension Status by Educational Attainment Group', fontsize=14, fontweight='bold')
plt.xlabel('Educational Attainment Group', fontsize=12)
plt.ylabel('# of Adults', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Hypertension Status')

ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: format(int(x), ',')))

plt.tight_layout()
plt.show()

#######
# Sex
#######
# Recode HYPERTENYR values for readability in graph
df_imputed['SEX_label'] = df_imputed['SEX'].replace({1: 'Male', 2: 'Female'})
# Create crosstab and reorder
sex_htn_counts = pd.crosstab(df_imputed['SEX_label'], df_imputed['HYPERTENYR_label'])
sex_htn_counts = sex_htn_counts[['HTN', 'No HTN']]


#set colors that go with presentation
pres_colors = ['#B01513', '#A6A6A6']  

#comparative bar chart
ax = sex_htn_counts.plot(
    kind='bar',
    stacked=True,
    figsize=(8,5),
    color=pres_colors
)

# set labels and formatting
plt.title('Figure 2: Hypertension Status by Sex', fontsize=14, fontweight='bold')
plt.xlabel('Sex', fontsize=12)
plt.ylabel('# of Adults', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Hypertension Status')

#add comma to count
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: format(int(x), ',')))

#add label for total count on ends of the bars
totals = sex_htn_counts.sum(axis=1)
#for loop to add the counts
for idx, total in enumerate(totals):
    ax.text(idx, total + (total * 0.01),  f'{total:,}', 
        ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()

#######
# Race/ethnicity
#######
# Recode HYPERTENYR values for readability
df_imputed['HISPRACE_label'] = df_imputed['HISPRACE'].replace({1: 'Hispanic', 2: 'White', 3: 'Black/African Am.', 4: 'Asian', 5: 'Am. Indian/Alaskan Native', 6: 'Mixed Am. Indian/Alaskan Native', 7: 'Other multiple races'})

#create crosstab and reorder
race_htn_counts = pd.crosstab(df_imputed['HISPRACE_label'], df_imputed['HYPERTENYR_label'])
race_htn_counts = race_htn_counts[['HTN', 'No HTN']]
race_htn_counts = race_htn_counts.sort_values(by=['HTN', 'No HTN'], ascending=True)

#set colors that go with presentation
pres_colors = ['#B01513', '#A6A6A6']

#create stacked horizontal bar chart
ax = race_htn_counts.plot(
    kind='barh',
    stacked=True,
    figsize=(8, 5),
    color=pres_colors
)

#add label for total count on ends of the bars
totals = race_htn_counts.sum(axis=1)
#set positiion since graph is horizontal
rightmost_bars = ax.containers[-1]
#for loop to add the counts
for bar, total in zip(rightmost_bars, totals):
    ax.text(bar.get_x() + bar.get_width() + 50, 
        bar.get_y() + bar.get_height() / 2,   f"{total:,}",                         
        va='center', ha='left',fontsize=10, fontweight='bold')
    
#set labels and formatting
plt.title('Figure 3: Hypertension Status by Race/Ethnicity', fontsize=14, fontweight='bold')
plt.xlabel('# of Adults', fontsize=12)
plt.ylabel('Race/Ethnicity', fontsize=12)
plt.legend(title='Hypertension Status', loc='lower right')

# add commas to x-axis numbers
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: format(int(x), ',')))

plt.tight_layout()
plt.show()

######################################
# Mental Health indicators
######################################

#######
# GADANX
#######
# Recode HYPERTENYR values for readability
df_imputed['GADANX_label'] = df_imputed['GADANX'].replace({0: 'Not at all', 1: 'Several days', 2: 'More than half the days', 3: 'Nearly every day'})


#create crosstab and reorder
gadanx_htn_counts = pd.crosstab(df_imputed['GADANX_label'], df_imputed['HYPERTENYR_label'])
gadanx_htn_counts = gadanx_htn_counts[['HTN', 'No HTN']]
gadanx_htn_counts = gadanx_htn_counts.sort_values(by=['HTN', 'No HTN'], ascending=False)

# set colors that go with presentation
pres_colors = ['#B01513', '#A6A6A6'] 

#comparative bar chart
ax = gadanx_htn_counts.plot(
    kind='bar',
    stacked=True,
    figsize=(8,5),
    color=pres_colors
)

# set labels and formatting
plt.title('Feel Anxious or Nervous in past 2 weeks by Hypertension Status', fontsize=14, fontweight='bold')
plt.xlabel('Feel Anxious/Nervous past 2 wks', fontsize=12)
plt.ylabel('# of Adults', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Hypertension Status')

# add commas
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: format(int(x), ',')))

plt.tight_layout()
plt.show()


#######
# PHQDEP
#######
# Recode HYPERTENYR values for readability
df_imputed['PHQDEP_label'] = df_imputed['PHQDEP'].replace({0: 'Not at all', 1: 'Several days', 2: 'More than half the days', 3: 'Nearly every day'})


#create crosstab and reorder
phqdep_htn_counts = pd.crosstab(df_imputed['PHQDEP_label'], df_imputed['HYPERTENYR_label'])
phqdep_htn_counts = phqdep_htn_counts[['HTN', 'No HTN']]
phqdep_htn_counts = phqdep_htn_counts.sort_values(by=['HTN', 'No HTN'], ascending=False)

# set colors that go with presentation
pres_colors = ['#B01513', '#A6A6A6']  

#comparative bar chart
ax = phqdep_htn_counts.plot(
    kind='bar',
    stacked=True,
    figsize=(8,5),
    color=pres_colors
)

# set labels and formatting
plt.title('Feel Down/Depressed/Hopeless in past 2 weeks by Hypertension Status', fontsize=14, fontweight='bold')
plt.xlabel('Feel Down/Depressed/Hopeless past 2 wks', fontsize=12)
plt.ylabel('# of Adults', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Hypertension Status')

# add commas
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: format(int(x), ',')))

plt.tight_layout()
plt.show()


gadanx_htn_counts

for col in df_imputed.columns:
    print(f"Column: {col}")
    print(df_imputed[col].value_counts(dropna=False))  # include NaNs
    print('-'*40)


######################################
# PCA/Dimensionality Reduction
######################################

#create dfs for features and target variables
X = df_final.drop(columns=['HYPERTENYR', 'NHISPID', 'HYPERTENYR_label'], errors='ignore')
y = df_final['HYPERTENYR']

#use scaler function from sklearn so that I'm positive that all variables are 0-1 
numeric_cols = X.select_dtypes(include=['number']).columns
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X[numeric_cols])

#setting threshold to 85%
#also tried 90% but chose 85% to lower the number of variables (69 vs 77)
pca = PCA(n_components=0.85)
pca.fit(X_scaled)

print("Number of components to explain 85% variance:", pca.n_components_)


#loadings per feature across selected components using absolute value
loadings = pd.DataFrame(abs(pca.components_).T,
                        columns=[f'PC{i+1}' for i in range(pca.n_components_)],
                        index=numeric_cols)

#find sum and correlations
loadings['contrib_total'] = loadings.sum(axis=1)
correlation = X[numeric_cols].corrwith(y).abs()

#take PCA contribution and correlation together
loadings['corr_w_HTN'] = correlation
loadings['combined_score'] = loadings['contrib_total'] * loadings['corr_w_HTN']

#create df with top 15 to use for modeling cross validation
top_features_15 = loadings.sort_values('combined_score', ascending=False).head(15)
#print
print("Top 15 features contributing to HYPERTENYR:")
print(top_features_15[['contrib_total', 'corr_w_HTN', 'combined_score']])

#create df with top 30 as well to use for potential feature list for modeling cross validation
top_features_30 = loadings.sort_values('combined_score', ascending=False).head(30)
#print
print("Top 30 features contributing to HYPERTENYR:")
print(top_features_30[['contrib_total', 'corr_w_HTN', 'combined_score']])


#####
#graph top 15
#####
#create df with just top 15 features for graphing for presentation
top_features_plot = top_features_15.head(15).sort_values('combined_score')

#clean up label names for top 15 for graph
feature_labels = {
    'HISPRACE_3': 'Race/ethnicity - Black/African American',
    'AGE_GRPS_25-34': 'Age 25-34',
    'AGE_GRPS_35-44': 'Age 35-44',
    'HISPRACE_2': 'Race/ethnicity - White',
    'SATISFIED_13': 'Life satisfaction - Very Satisfied',
    'DISRESPCT_4': 'Disrespect frequency - Less than once a yr',
    'PHQINTR_0': 'Little interest in doing things last 2 wks - Not at all',
    'EDUC_GRPS_Graduate or professional degree': 'Education level - Grad/professional degree',
    'FAMSIZECAT_GRPS_Has children': 'Has children',
    'FAMSIZECAT_GRPS_No children': 'Has no children',
    "EDUC_GRPS_Bachelor's degree": "Education level - Bachelor's degree ",
    "MARSTCUR_GRPS_Married": "Married",
    'MARSTCUR_GRPS_Not married': 'Not married',
    'EDUC_GRPS_Less than high school': 'Education level - Less than HS',
    'GADWORCTRL_0': 'Not able to stop/control worrying last 2 wks - Not at all'
    
}

#use clean labels
top_features_plot['top15_labels'] = [
    feature_labels.get(idx, idx) for idx in top_features_plot.index]


#create plot of top 15
plt.figure(figsize=(8,6))
plt.barh(top_features_plot['top15_labels'], 
         top_features_plot['combined_score'], 
         color='#B01513')  

#labels and formatting
plt.title('Figure 4: Top 15 Features Contributing to Hypertension (PCA + Correlation)', fontsize=14, fontweight='bold')
plt.xlabel('Combined Score (PCA Contribution × Correlation with HTN)', fontsize=12)
plt.ylabel('Feature', fontsize=12)

#create for loop to add value labels at end of bars
for i, v in enumerate(top_features_plot['combined_score']):
    plt.text(v + 0.01*v, i, f"{v:.3f}", va='center', fontsize=9)

plt.tight_layout()
plt.show()



######################################
######################################
# Model Building and Evaluation
######################################
######################################


######################################
# Determine variable groups
######################################
dataused = df_final.copy()
target = 'HYPERTENYR'

#define three sets of feature variables

#top 15 features based on PCA contribution and correlation
features1 = top_features_15.index.tolist()

#select features related to depression and anxiety (excluding the result from the GAD2 and PHQ2 screenings because that is redundant)
features2 = ['ANXIETYEV_1', 'ANXIETYEV_2',
    'DEPFREQ_1', 'DEPFREQ_2', 'DEPFREQ_3', 'DEPFREQ_4', 'DEPFREQ_5',
    'DEPRX_1', 'DEPRX_2',
    'GADANX_0', 'GADANX_1', 'GADANX_2', 'GADANX_3',
    'GADWORCTRL_0', 'GADWORCTRL_1', 'GADWORCTRL_2', 'GADWORCTRL_3',
    'PHQDEP_0', 'PHQDEP_1', 'PHQDEP_2', 'PHQDEP_3',
    'PHQINTR_0', 'PHQINTR_1', 'PHQINTR_2', 'PHQINTR_3',
    'WORFREQ_1', 'WORFREQ_2', 'WORFREQ_3', 'WORFREQ_4', 'WORFREQ_5',
    'WORRX_1', 'WORRX_2'] 

#all variables
features3 = [col for col in dataused.columns if col != 'HYPERTENYR']

#define X and Y for cross validation
X_sets = {
    "model1": dataused[features1],
    "model2": dataused[features2],
    "model3": dataused[features3]
}

y = dataused[target]

######################################
# Single Cross validation
######################################
#note: the single cross validation function was used to help determine appropriate hyperparameters prior to implementing double cross validation to save computing time

#determining folds and setting seed
cv = StratifiedKFold(n_splits=10, random_state=123, shuffle=True)


#create function to tune model using GridSearchCV (similar to tuneGrid in train() in R studio package caret) and output both accuracy and AUC (area under ROC)

def func_model_tune(model, param_grid, X, y, name):
    pipe = Pipeline([
        ('smote', SMOTE(random_state=123)), #using SMOTE for imbalance in hTN target var
        ('scaler', StandardScaler()),('model', model)])
    
    with joblib.parallel_backend('loky'):
        grid = GridSearchCV( estimator=pipe, param_grid=param_grid, scoring='accuracy' #'roc_auc'
              ,cv=cv, n_jobs=-1)
        grid.fit(X, y)
    best_acc = grid.best_score_
    
    #calc AUC using cross_val_predict on the best model
    best_pipe = grid.best_estimator_
    y_pred_proba = cross_val_predict(best_pipe, X, y, cv=cv, method='predict_proba', n_jobs=-1)[:, 1]
    auc_score = roc_auc_score(y, y_pred_proba)
    
    print(f"{name} Accuracy: {best_acc:.4f} | AUC: {auc_score:.4f} | Hyperparameters: {grid.best_params_}")
    return grid, best_acc, auc_score



######################################
# Double Cross validation
######################################
#create 10 fold cv for inner and 5 fold cv for outer loop
outer_cv = StratifiedKFold(n_splits=5, random_state=123, shuffle=True)
inner_cv = StratifiedKFold(n_splits=10, random_state=123,  shuffle=True)

#create another function (similar to the single one above) for double cv with inner/outer loops
def func_model_tune_dbl_cv(model, param_grid, X, y, name):
    outer_acc_scores = []
    outer_auc_scores = []

    for train_idx, test_idx in outer_cv.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        #inner loop that will tune hyperparameters
        inner_pipe = Pipeline([
            ('smote', SMOTE(random_state=123)),#using SMOTE for imbalance in hTN target var
            ('scaler', StandardScaler()),('model', model)])

        with joblib.parallel_backend('loky'):
            inner_grid = GridSearchCV(estimator=inner_pipe, param_grid=param_grid, scoring='accuracy',
                cv=inner_cv, n_jobs=-1)
            inner_grid.fit(X_train, y_train)

        best_inner_pipe = inner_grid.best_estimator_

        #evaluating best outer modell
        y_pred = best_inner_pipe.predict(X_test)
        y_pred_proba = best_inner_pipe.predict_proba(X_test)[:, 1]

        outer_acc_scores.append(accuracy_score(y_test, y_pred))
        outer_auc_scores.append(roc_auc_score(y_test, y_pred_proba))
    #return max acc and auc
    max_acc = np.max(outer_acc_scores)
    max_auc = np.max(outer_auc_scores)

    print(f"{name} Double CV Accuracy: {max_acc:.4f} | Double CV AUC: {max_auc:.4f}")

    return max_acc, max_auc


################
#KNN models with tuning hyperparameters
################
#the hyperparameter for KNN is based on squartroot of observations
math.sqrt(dataused.shape[0])
#square root is ~95 so going below and over  by ~90 for n neighbors
knn_grid = {'model__n_neighbors': [k for k in range(5, 180, 5)]}

#single cv
fit_knn1, acc_knn1, auc_knn1 = func_model_tune(KNeighborsClassifier(), knn_grid, X_sets['model1'], y, 'KNN Model 1')
fit_knn2, acc_knn2, auc_knn2 = func_model_tune(KNeighborsClassifier(), knn_grid, X_sets['model2'], y, 'KNN Model 2')
fit_knn3, acc_knn3, auc_knn3 = func_model_tune(KNeighborsClassifier(), knn_grid, X_sets['model3'], y, 'KNN Model 3')

#double cv
dbl_acc_knn1, dbl_auc_knn1 = func_model_tune_dbl_cv(KNeighborsClassifier(), knn_grid, X_sets['model1'], y, "KNN Model 1")
dbl_acc_knn2, dbl_auc_knn2 = func_model_tune_dbl_cv(KNeighborsClassifier(), knn_grid, X_sets['model2'], y, "KNN Model 2")
dbl_acc_knn3, dbl_auc_knn3 = func_model_tune_dbl_cv(KNeighborsClassifier(), knn_grid, X_sets['model3'], y, "KNN Model 3")

################
#Random forest models with tuning hyperparameters
################
#the max_features lists are based around the square root of the number of predictors and the total number of predictors
len(features1)
math.sqrt(len(features1))
rf_grid1 = {'model__n_estimators': [500], 'model__max_features': [2,3,4,5,6,15]}

len(features2)
math.sqrt(len(features2))
rf_grid2 = {'model__n_estimators': [500], 'model__max_features': [4,5,6,7,8,32]}

len(features3)
math.sqrt(len(features3))
rf_grid3 = {'model__n_estimators': [500], 'model__max_features': [10,11,12,13,14,136]}

#single cv
fit_rf1, acc_rf1, auc_rf1 = func_model_tune(RandomForestClassifier(random_state=123), rf_grid1, X_sets['model1'], y, 'RF Model 1')
fit_rf2, acc_rf2, auc_rf2 = func_model_tune(RandomForestClassifier(random_state=123), rf_grid2, X_sets['model2'], y, 'RF Model 2')
fit_rf3, acc_rf3, auc_rf3 = func_model_tune(RandomForestClassifier(random_state=123), rf_grid3, X_sets['model3'], y, 'RF Model 3')

#double cv
dbl_acc_rf1, dbl_auc_rf1 = func_model_tune_dbl_cv(RandomForestClassifier(random_state=123), rf_grid1, X_sets['model1'], y, "RF Model 1")
dbl_acc_rf2, dbl_auc_rf2 = func_model_tune_dbl_cv(RandomForestClassifier(random_state=123), rf_grid2, X_sets['model2'], y, "RF Model 2")
dbl_acc_rf3, dbl_auc_rf3 = func_model_tune_dbl_cv(RandomForestClassifier(random_state=123), rf_grid3, X_sets['model3'], y, "RF Model 3")


################
#XGBoost models with tuning hyperparameters
################
#setting non-tuned parameters based on DS740 recomendations
xgb_base = XGBClassifier(gamma=0,
    min_child_weight=1,
    subsample = .75,
    eval_metric='logloss',
    random_state=123)

#tuning n of trees, max depth and the learning rate based on DS740 recommendations
xgb_grid = {'model__n_estimators': [50, 75, 100, 125, 150],
    'model__max_depth': [2, 3, 4, 5, 6, 7, 8, 9],
    'model__learning_rate': [0.2, 0.3, 0.4, 0.5]}

#single cv
fit_xgb1, acc_xgb1, auc_xgb1 = func_model_tune(xgb_base, xgb_grid, X_sets['model1'], y, 'XGB Model 1')
fit_xgb2, acc_xgb2, auc_xgb2 = func_model_tune(xgb_base, xgb_grid, X_sets['model2'], y, 'XGB Model 2')
fit_xgb3, acc_xgb3, auc_xgb3 = func_model_tune(xgb_base, xgb_grid, X_sets['model3'], y, 'XGB Model 3')

#double cv
dbl_acc_xgb1, dbl_auc_xgb1 = func_model_tune_dbl_cv(xgb_base, xgb_grid, X_sets['model1'], y, "XGB Model 1")
dbl_acc_xgb2, dbl_auc_xgb2 = func_model_tune_dbl_cv(xgb_base, xgb_grid, X_sets['model2'], y, "XGB Model 2")
dbl_acc_xgb3, dbl_auc_xgb3 = func_model_tune_dbl_cv(xgb_base, xgb_grid, X_sets['model3'], y, "XGB Model 3")

################
#Baseline logistic regression models
################

#there isn't any tuning for a logistic regression but I'm going to create a placeholder grid so I can use the same func_model_tune function
logreg_grid = {'model__C': [1.0]}

#single cv
fit_logreg1, acc_logreg1, auc_logreg1 = func_model_tune(LogisticRegression(random_state=123),logreg_grid,X_sets['model1'],y,'Logistic Regression Model 1')
fit_logreg2, acc_logreg2, auc_logreg2 = func_model_tune(LogisticRegression(random_state=123),logreg_grid,X_sets['model2'],y,'Logistic Regression Model 2')
fit_logreg3, acc_logreg3, auc_logreg3 =func_model_tune(LogisticRegression(random_state=123),logreg_grid,X_sets['model3'],y,'Logistic Regression Model 3')

#double cv
dbl_acc_logreg1, dbl_auc_logreg1 = func_model_tune_dbl_cv(LogisticRegression(random_state=123), logreg_grid, X_sets['model1'], y, "LogReg Model 1")
dbl_acc_logreg2, dbl_auc_logreg2 = func_model_tune_dbl_cv(LogisticRegression(random_state=123), logreg_grid, X_sets['model2'], y, "LogReg Model 2")
dbl_acc_logreg3, dbl_auc_logreg3 = func_model_tune_dbl_cv(LogisticRegression(random_state=123), logreg_grid, X_sets['model3'], y, "LogReg Model 3")

################
#Model comparison
################

##checking single CV first
#all accuracy values
all_Acc_CV = [acc_knn1, acc_knn2, acc_knn3, acc_rf1, acc_rf2, acc_rf3, acc_xgb1, acc_xgb2, acc_xgb3, acc_logreg1, acc_logreg2, acc_logreg3]

#all AUC values
all_AUC_CV = [auc_knn1, auc_knn2, auc_knn3, auc_rf1, auc_rf2, auc_rf3, auc_xgb1, auc_xgb2, auc_xgb3, auc_logreg1, auc_logreg2, auc_logreg3]

#set names of models
names = ['KNN1', 'KNN2', 'KNN3', 'RF1', 'RF2', 'RF3','XGB1', 'XGB2', 'XGB3', 'LogReg1', 'LogReg2', 'LogReg3']


best_acc_index = np.argmax(all_Acc_CV)
best_auc_index = np.argmax(all_AUC_CV)

print("\nBest accuracy model from single CV:", names[best_acc_index], "with accuracy:", all_Acc_CV[best_acc_index])
print("Best AUC model from single CV:", names[best_auc_index], "with AUC:", all_AUC_CV[best_auc_index])

###double cv
#double CV accuracy
all_Acc_DCV = [dbl_acc_knn1, dbl_acc_knn2, dbl_acc_knn3, dbl_acc_rf1, dbl_acc_rf2, dbl_acc_rf3, dbl_acc_xgb1, dbl_acc_xgb2, dbl_acc_xgb3, dbl_acc_logreg1, dbl_acc_logreg2, dbl_acc_logreg3]

#all AUC values
all_AUC_DCV = [dbl_auc_knn1, dbl_auc_knn2, dbl_auc_knn3, dbl_auc_rf1, dbl_auc_rf2, dbl_auc_rf3, dbl_auc_xgb1, dbl_auc_xgb2, dbl_auc_xgb3, dbl_auc_logreg1, dbl_auc_logreg2, dbl_auc_logreg3]

#set names of models
names = ['KNN1', 'KNN2', 'KNN3', 'RF1', 'RF2', 'RF3','XGB1', 'XGB2', 'XGB3', 'LogReg1', 'LogReg2', 'LogReg3']

#best models based on acc/auc
best_acc_dcv_index = np.argmax(all_Acc_DCV)
best_auc_dcv_index = np.argmax(all_AUC_DCV)

print("Best accuracy model from double CV:", names[best_acc_dcv_index], "with accuracy:", all_Acc_DCV[best_acc_dcv_index])
print("Best AUC model from double CV:", names[best_auc_dcv_index], "with AUC:", all_AUC_DCV[best_auc_dcv_index])


################
# Graph accuracy for all 9 models
################

model_labels = [
    'KNN - Group 1', 'KNN - Group 2', 'KNN - Group 3',
    'RF - Group 1',  'RF - Group 2',  'RF - Group 3',
    'XGB - Group 1',  'XGB - Group 2',  'XGB - Group 3',
    'LogReg - Group 1', 'LogReg - Group 2', 'LogReg - Group 3'
]

acc_graph = pd.DataFrame({'Model_Type': model_labels,'Accuracy': all_Acc_DCV})

#scatterplot using presentation color
plt.figure(figsize=(10,6))
plt.scatter(acc_graph['Model_Type'], acc_graph['Accuracy'], color='#B01513', s=100)

max_idx = acc_graph['Accuracy'].idxmax()

#adding labels above the dots with max bolded
for i, row in acc_graph.iterrows():
    fontweight = 'bold' if i == max_idx else 'normal'
    plt.text(i, row['Accuracy'] + 0.02, f"{row['Accuracy']:.3f}", 
             ha='center', va='bottom', fontsize=11, fontweight=fontweight)

#group by model type
group_boundaries = [2.5, 5.5, 8.5]
for x in group_boundaries:
    plt.axvline(x=x, color='gray', linestyle='--', alpha=0.5)
    
#set labels and titles
plt.ylabel("Accuracy")
plt.xlabel("Model")
plt.title("Figure 5: Accuracy of KNN, Random Forest, XGBoost and Logistic Regression Models")

#rotate x-axis labels since they are long
plt.xticks(rotation=45)

#adjust spacing
plt.ylim(0, acc_graph['Accuracy'].max() + 0.1)

plt.tight_layout()
plt.show()


################
# Graph AUC for all 9 models
################

model_labels = [
    'KNN - Group 1', 'KNN - Group 2', 'KNN - Group 3',
    'RF - Group 1',  'RF - Group 2',  'RF - Group 3',
    'XGB - Group 1',  'XGB - Group 2',  'XGB - Group 3',
    'LogReg - Group 1', 'LogReg - Group 2', 'LogReg - Group 3'
]

auc_graph = pd.DataFrame({'Model_Type': model_labels,'AUC': all_AUC_DCV})

#scatterplot using presentation color
plt.figure(figsize=(10,6))
plt.scatter(auc_graph['Model_Type'], auc_graph['AUC'], color='#B01513', s=100)


max_idx = auc_graph['AUC'].idxmax()

#adding labels above the dots with max bolded
for i, row in auc_graph.iterrows():
    fontweight = 'bold' if i == max_idx else 'normal'
    plt.text(i, row['AUC'] + 0.03, f"{row['AUC']:.3f}", 
             ha='center', va='bottom', fontsize=11, fontweight=fontweight)


#group by model type
group_boundaries = [2.5, 5.5, 8.5]
for x in group_boundaries:
    plt.axvline(x=x, color='gray', linestyle='--', alpha=0.5)
    
#set labels and titles
plt.ylabel("AUC")
plt.xlabel("Model")
plt.title("Figure 7: AUC of KNN, Random Forest, XGBoost, and Logistic Regression Models")

#rotate x-axis labels since they are long
plt.xticks(rotation=45)

#adjust spacing
plt.ylim(0, auc_graph['AUC'].max() + 0.1)

plt.tight_layout()
plt.show()


################
# Graph variable importance for best performing model
################

#get estimator for LogReg - Group 3 because it performed the best
logreg_pipe = fit_logreg3.best_estimator_

#get model as object
logreg_model = logreg_pipe.named_steps['model']

#get features for group 3 since that feature group performed best
feature_names = X_sets['model3'].columns

#take absolute value for coefficients
coef_importance = np.abs(logreg_model.coef_[0])

#creating df for graphing 
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': coef_importance
})

#sort by importance
importance_df = importance_df.sort_values(by='Importance', ascending=False).head(10)

#create graph with presentation color
plt.figure(figsize=(10,6))
plt.barh(importance_df['Feature'], importance_df['Importance'], color='#B01513')
plt.xlabel('Absolute Coefficient Value (Importance)')
plt.ylabel('Feature')
plt.title('Figure 6: Variable Importance for Logistic Regression - Group 3')
plt.gca().invert_yaxis() 
plt.tight_layout()
plt.show()
