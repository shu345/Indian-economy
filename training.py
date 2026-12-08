#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error
import joblib


# In[2]:


economy=pd.read_csv('India_macro_worldbank.csv')


# In[3]:


economy


# In[4]:


economy.shape


# In[5]:


economy.info()


# In[6]:


economy.isnull().sum()


# In[7]:


economy.describe() # Stastical information.


# In[8]:


economy.duplicated().sum()


# In[9]:


economy['year'].value_counts()


# In[10]:


economy.groupby('year')['gdp_growth'].sum().plot()


# In[11]:


x=economy[['year']]


# In[12]:


y=economy[['gdp_usd']]


# In[13]:


# Data split in training and testing.

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=False)


# In[14]:


x_train


# In[15]:


# Feture enginering


# In[16]:


economy['GNP']=economy['gdp_usd']+economy['imports_pct_gdp']-economy['exports_pct_gdp']


# In[17]:


economy


# In[18]:


economy.drop(columns=['cpi','unemployment','capital_formation','gov_consumption','current_account'],inplace=True)


# In[19]:


economy


# In[20]:


#import model and start training

from sklearn.linear_model import LinearRegression

model = LinearRegression()


# In[21]:


model.fit(x_train,y_train)


# In[22]:


year=20


# In[23]:


model.predict([[year]])


# In[24]:


economy['y_predict']=model.predict(x)


# In[25]:


economy.groupby('year')['y_predict'].sum().plot()


# In[26]:


joblib.dump(model,'economyr.pkl')


# In[ ]:




