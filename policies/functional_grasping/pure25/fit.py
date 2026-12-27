import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
z=dict(np.load('trainfeatures.npz'))
X=z['x'];y=z['y'];b=z['b']
K=1024
def learn(cls,Y,mask,name):
 good=np.flatnonzero(mask)
 fit=good[good>=K];val=good[good<K]
 m=cls(n_estimators=160,random_state=123,max_features=.15,min_samples_leaf=2,n_jobs=8).fit(X[fit],Y[fit])
 pr=m.predict(X[val])
 print(name,len(val),np.mean(np.abs(pr-Y[val])),np.mean(np.abs(pr-Y[val])<.09),flush=True)
 w=[]
 for model in m.estimators_:
  t=model.tree_
  v=t.value[:,0,:]
  if v.shape[1]==2:v=(v[:,1]/v.sum(1))[:,None]
  w.append(np.c_[t.children_left,t.children_right,t.feature,t.threshold,v])
 dst=np.zeros((len(w),max(len(t) for t in w),5),'f')
 for j,t in enumerate(w):dst[j,:len(t)]=t
 np.savez_compressed(name+'.npz',tree=dst)
learn(ExtraTreesClassifier,y,y>=0,'axis')
learn(ExtraTreesRegressor,b,y==1,'bound')
